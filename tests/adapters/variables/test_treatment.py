"""処置変数のプラグイン(adapters/variables/treatment/)のテスト。"""

import pandas as pd
import pytest

from adapters.variables.treatment.industry_spending import (
    FIRST_YEAR,
    LAST_YEAR,
    IndustrySpending,
    fiscal_year_amounts,
    science_budget,
)
from adapters.variables.treatment.public_investment import PublicInvestment
from core.period import quarters
from core.scenario import Destination
from core.timeline import COMMON
from fakes import FakeDataSource

OIL = ("石油及びエネルギー需給構造高度化対策", "石油及びエネルギー需給構造高度化勘定")
COAL = ("石油及びエネルギー需給構造高度化対策", "石炭勘定")
SITING = ("電源開発促進対策", "電源立地勘定")
DEMAND = ("エネルギー対策", "エネルギー需給勘定")
COMPENSATION = ("エネルギー対策", "原子力損害賠償支援勘定")
CHIPS = ("エネルギー対策", "先端半導体・人工知能関連技術勘定")

SETTLEMENT_YEARS = range(2003, 2025)
BUDGET_ROWS = [(2025, "補正後予算"), (2026, "当初予算")]


def t08(extra=None):
    years = range(FIRST_YEAR, 2003)
    columns = {OIL: 400.0, COAL: 80.0, SITING: 100.0}
    columns.update(extra or {})
    frame = pd.DataFrame({k: [v] * len(years) for k, v in columns.items()}, index=pd.PeriodIndex(years, freq="Y"))
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["account", "sub_account"])
    return frame


def t09(extra=None):
    rows = [(pd.Period(str(y), "Y"), "決算") for y in SETTLEMENT_YEARS]
    rows += [(pd.Period(str(y), "Y"), kind) for y, kind in BUDGET_ROWS]
    columns = {
        (*DEMAND, "燃料安定供給対策費"): 500.0,
        (*DEMAND, "国債整理基金特別会計へ繰入"): 1400.0,
        (*DEMAND, "脱炭素成長型経済構造移行推進先端半導体・人工知能関連技術勘定へ繰入"): 30.0,
        (*DEMAND, "予備費"): 3.0,
        (*COMPENSATION, "国債整理基金特別会計へ繰入"): 8000.0,
        (*CHIPS, "先端半導体・人工知能関連技術対策費"): 30.0,
    }
    columns.update(extra or {})
    frame = pd.DataFrame({k: [v] * len(rows) for k, v in columns.items()}, index=pd.MultiIndex.from_tuples(rows))
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["account", "sub_account", "item"])
    return frame


def budget(column, values):
    return pd.DataFrame({"目名": [f"目{i}" for i in range(len(values))], column: values})


def sources(t08_extra=None, t09_extra=None, previous=(2000.0,)):
    t20 = pd.DataFrame({"科学技術振興費": [1000.0] * 32}, index=pd.period_range("1993", "2024", freq="Y"))
    return {
        "mof_fiscal_stats": FakeDataSource(
            "mof_fiscal_stats", {"t20": t20, "t08": t08(t08_extra), "t09": t09(t09_extra)}
        ),
        "mof_budget": FakeDataSource(
            "mof_budget",
            {
                "fy2025_initial": budget("令和7年度要求額(千円)", [1200.0, 300.0]),
                "fy2025_supplementary": budget("補正要求差引額(千円)", [500.0]),
                "fy2026_initial": pd.concat(
                    [budget("令和8年度要求額(千円)", [1400.0]), budget("前年度予算額(千円)", list(previous))], axis=1
                ),
                "fy2026_supplementary": budget("補正要求差引額(千円)", []),
            },
        ),
    }


def test_annual_amounts_switch_from_table8_to_table9():
    amounts = fiscal_year_amounts(sources())
    assert amounts.index.tolist() == list(range(FIRST_YEAR, LAST_YEAR + 1))
    # 2002年度まで：第8表の勘定の合計(石炭勘定を除く)
    assert amounts[2002] == 1000 + 400 + 100
    # 2003年度から：繰入・予備費・原子力損害賠償支援勘定を除いた項の合計
    assert amounts[2003] == 1000 + 500 + 30
    # 2025年度：当初の要求額＋補正の差引額。2026年度：当初の要求額(補正は該当なし)
    assert amounts[2025] == 2000 + 500 + 30
    assert amounts[2026] == 1400 + 500 + 30


def test_science_budget_is_last_year_science_in_trillion_yen():
    # 2026年度の科学技術振興費(当初の要求額＋補正の差引額。ここでは補正は該当なし)を兆円で
    assert science_budget(sources()) == pytest.approx(1400 * 1e-9)


def test_history_spreads_each_fiscal_year_over_four_quarters():
    plugin = IndustrySpending()
    history = plugin.build_history(sources())
    assert history.name == "industry_spending"
    assert history.index[0] == pd.Period("1993Q2", "Q")
    assert history.index[-1] == pd.Period("2027Q1", "Q")
    # 1994Q1 は1993年度
    assert history[pd.Period("1994Q1", "Q")] == pytest.approx(1500 * 1e-9 / 4)
    assert history[quarters("2026Q2", "2027Q1")].tolist() == pytest.approx([1930 * 1e-9 / 4] * 4)
    assert plugin.destination is Destination.INDUSTRY_SPENDING


def test_future_repeats_fiscal_2026_value():
    plugin = IndustrySpending()
    srcs = sources()
    history = plugin.build_history(srcs).loc[:"2026Q2"]
    future = plugin.build_future(history, srcs, COMMON)
    assert future.index.equals(COMMON)
    assert future.tolist() == pytest.approx([1930 * 1e-9 / 4] * 3)


def test_future_rejects_quarters_outside_fiscal_2026():
    plugin = IndustrySpending()
    srcs = sources()
    history = plugin.build_history(srcs).loc[:"2026Q2"]
    with pytest.raises(ValueError, match="2026年度の外"):
        plugin.build_future(history, srcs, quarters("2026Q3", "2027Q2"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"t08_extra": {("石油及びエネルギー需給構造高度化対策", "新しい勘定"): 1.0}},
        {"t09_extra": {("エネルギー対策", "新しい勘定", "対策費"): 1.0}},
    ],
)
def test_unknown_account_with_values_is_rejected(kwargs):
    with pytest.raises(ValueError, match="扱いを決めていない勘定"):
        fiscal_year_amounts(sources(**kwargs))


def test_unknown_account_without_values_is_allowed():
    extra = {("石油及びエネルギー需給構造高度化対策", "新しい勘定"): float("nan")}
    assert fiscal_year_amounts(sources(t08_extra=extra))[2002] == 1500


def test_science_2025_must_match_previous_year_budget_of_2026():
    with pytest.raises(ValueError, match="前年度予算額"):
        fiscal_year_amounts(sources(previous=(1999.0,)))


def investment_sources():
    periods = quarters("2023Q1", "2025Q2")
    annualized = pd.DataFrame({"GDP": 0.0, "PublicInvestment": [40_000.0] * len(periods)}, index=periods)  # 10億円、年率
    years = pd.period_range("2023", "2024", freq="Y")
    matrix = pd.DataFrame(
        {
            ("研究・開発", "公的非金融企業"): [400.0, 500.0],
            ("研究・開発", "公的金融機関"): [0.0, 0.0],
            ("研究・開発", "一般政府"): [3_600.0, 3_500.0],
            ("総固定資本形成合計", "公的非金融企業"): [10_000.0, 10_000.0],
            ("総固定資本形成合計", "公的金融機関"): [0.0, 0.0],
            ("総固定資本形成合計", "一般政府"): [30_000.0, 30_000.0],
        },
        index=years,
    )
    matrix.columns = pd.MultiIndex.from_tuples(matrix.columns)
    return {
        "esri_qe": FakeDataSource("esri_qe", {"gaku-mk": annualized}),
        "esri_annual": FakeDataSource("esri_annual", {"fixed_capital_matrix": matrix}),
    }


def test_public_investment_subtracts_research_by_year_then_by_last_share():
    plugin = PublicInvestment()
    history = plugin.build_history(investment_sources())
    assert history.name == "public_investment"
    assert history.index.equals(quarters("2023Q1", "2025Q2"))
    # 四半期の金額は 40,000/4 = 10,000(10億円) = 10兆円。研究開発は暦年の4分の1(4兆円/4 = 1兆円)
    assert history[quarters("2023Q1", "2024Q4")].tolist() == pytest.approx([9.0] * 8)
    # 2025年以降は2024年の割合(4,000/40,000 = 10%)を掛けて差し引く
    assert history[quarters("2025Q1", "2025Q2")].tolist() == pytest.approx([9.0, 9.0])
    assert plugin.destination is Destination.PUBLIC_INVESTMENT


def test_public_investment_after_last_year_moves_with_quarterly_value():
    sources = investment_sources()
    table = sources["esri_qe"].load("gaku-mk")
    table.loc[pd.Period("2025Q2", "Q"), "PublicInvestment"] = 48_000.0
    sources["esri_qe"] = FakeDataSource("esri_qe", {"gaku-mk": table})
    history = PublicInvestment().build_history(sources)
    assert history[pd.Period("2025Q2", "Q")] == pytest.approx(12.0 * 0.9)


def test_public_investment_rejects_quarters_without_annual_research():
    sources = investment_sources()
    table = sources["esri_qe"].load("gaku-mk")
    earlier = pd.DataFrame({"GDP": 0.0, "PublicInvestment": [40_000.0]}, index=quarters("2022Q4", "2022Q4"))
    sources["esri_qe"] = FakeDataSource("esri_qe", {"gaku-mk": pd.concat([earlier, table])})
    with pytest.raises(ValueError, match="研究開発の年次の値がない"):
        PublicInvestment().build_history(sources)


def test_public_investment_future_stays_at_last_quarter():
    plugin = PublicInvestment()
    sources = investment_sources()
    history = plugin.build_history(sources)
    future = plugin.build_future(history, sources, COMMON)
    assert future.index.equals(COMMON)
    assert future.tolist() == pytest.approx([history.iloc[-1]] * 3)
