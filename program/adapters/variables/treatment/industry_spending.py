"""産業向け政府支出(処置変数。Research-Spec.md 6.4節の1.)。

科学技術振興費(一般会計)とエネルギー対策特別会計の歳出の年度の額を足し、その4分の1を年度の4つの
四半期に均等に入れる(前処理の4.)。年度ごとの出典は次のとおり。

- 1993〜2002年度：科学技術振興費は財政統計の第20表の決算額、エネルギー対策特別会計は第8表の勘定ごとの
  決算額の合計(項ごとの第9表は2003年度からのため、繰入は除けない。前処理の3.)
- 2003〜2024年度：科学技術振興費は第20表の決算額、エネルギー対策特別会計は第9表の項ごとの決算額から
  繰入を除いた合計(前処理の2.・3.)
- 2025年度：科学技術振興費は当初予算(修正成立)の要求額と補正予算(第1号)の差引額の合計、
  エネルギー対策特別会計は第9表の補正後の予算(前処理の5.)
- 2026年度：科学技術振興費は当初予算の要求額と補正予算(第1号)の差引額の合計、
  エネルギー対策特別会計は第9表の当初予算(前処理の5.)

1994Q1 は1993年度に入るため、1993年度から作る。原子力損害賠償支援勘定と石炭勘定は除き、予算の予備費も除く。
未来の値(2026年度の残り)は、2026年度の額の4分の1をそのまま入れる(5章)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import spread_fiscal_year
from application.ports import DataSource, TreatmentVariablePlugin
from core.period import fiscal_year_quarters
from core.scenario import Destination
from core.variable_spec import Form, Role, Seasonal, VariableSpec

STATS_SOURCE = "mof_fiscal_stats"
BUDGET_SOURCE = "mof_budget"

FIRST_YEAR = 1993
"""最初の年度(1994Q1 を含む年度)。"""
ITEMIZED_FROM = 2003
"""第9表の項ごとの決算がある最初の年度。"""
LAST_SETTLEMENT = 2024
"""決算の最後の年度。"""
LAST_YEAR = 2026
"""最後の年度(予算の値)。"""

INCLUDED_ACCOUNTS = frozenset(
    {
        "石油及びエネルギー需給構造高度化勘定",
        "電源立地勘定",
        "電源多様化勘定",
        "電源利用勘定",
        "エネルギー需給勘定",
        "電源開発促進勘定",
        "先端半導体・人工知能関連技術勘定",
    }
)
"""合算する勘定(仕様書6.4節の勘定の一覧。2006年度までは統合前の特別会計の勘定)。"""
EXCLUDED_ACCOUNTS = frozenset({"原子力損害賠償支援勘定", "石炭勘定"})
"""合算しない勘定。これにも INCLUDED_ACCOUNTS にもない勘定に値があればエラーにする。"""

TRANSFER_SUFFIX = "繰入"
"""名前がこの語で終わる項は、支出でないため除く(前処理の3.)。"""
RESERVE = "予備費"
"""予算にだけある項。使い道が決まっていない枠のため除く(前処理の5.)。"""

SETTLEMENT = "決算"
BUDGET_KINDS = {2025: "補正後予算", 2026: "当初予算"}
"""予算の値を用いる年度 → 第9表の区分。"""

SCIENCE = "科学技術振興費"
SCIENCE_BUDGETS = {
    2025: (("fy2025_initial", "令和7年度要求額(千円)"), ("fy2025_supplementary", "補正要求差引額(千円)")),
    2026: (("fy2026_initial", "令和8年度要求額(千円)"), ("fy2026_supplementary", "補正要求差引額(千円)")),
}
"""予算の値を用いる年度 → 足す (key, 列) の組。"""
SCIENCE_PREVIOUS = ("fy2026_initial", "前年度予算額(千円)")
"""2025年度の値と一致するはずの列(2026年度の当初予算の前年度予算額)。"""

TRILLION_PER_THOUSAND_YEN = 1e-9


class IndustrySpending(TreatmentVariablePlugin):
    spec = VariableSpec(
        name="industry_spending",
        label="産業向け政府支出",
        role=Role.TREATMENT,
        form=Form.LOG100,
        seasonal=Seasonal.NONE,
        unit="兆円(年度の額の4分の1、名目)",
    )
    sources = (STATS_SOURCE, BUDGET_SOURCE)
    destination = Destination.INDUSTRY_SPENDING

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        annual = fiscal_year_amounts(sources)
        return spread_fiscal_year(annual * TRILLION_PER_THOUSAND_YEN).rename(self.spec.name)

    def build_future(
        self,
        history: pd.Series,
        sources: Mapping[str, DataSource],
        horizon: pd.PeriodIndex,
    ) -> pd.Series:
        last_year = fiscal_year_quarters(LAST_YEAR)
        outside = horizon.difference(last_year)
        if len(outside):
            raise ValueError(f"{self.spec.name}: {LAST_YEAR}年度の外の四半期は作らない：{', '.join(map(str, outside))}")
        value = history.loc[history.index.intersection(last_year)]
        if value.empty:
            raise ValueError(f"{self.spec.name}: 過去の系列に{LAST_YEAR}年度の四半期がない")
        return pd.Series(value.iloc[-1], index=horizon, name=self.spec.name)


def fiscal_year_amounts(sources: Mapping[str, DataSource]) -> pd.Series:
    """1993〜2026年度の、科学技術振興費とエネルギー対策特別会計の歳出の合計(千円)。索引は年度(整数)。"""
    science = science_amounts(sources)
    energy = energy_amounts(sources)
    return (science + energy).rename("industry_spending")


def science_budget(sources: Mapping[str, DataSource]) -> float:
    """最後の年度(2026年度)の科学技術振興費(兆円)。

    感度分析の「補正予算があった場合」(Research-Spec.md 5章 感度分析の4.)で、倍率を掛ける元の額。
    """
    return float(science_amounts(sources)[LAST_YEAR]) * TRILLION_PER_THOUSAND_YEN


def science_amounts(sources: Mapping[str, DataSource]) -> pd.Series:
    """科学技術振興費(千円)。決算は第20表、2025・2026年度は予定経費要求書から。"""
    t20 = sources[STATS_SOURCE].load("t20")[SCIENCE]
    t20.index = [period.year for period in t20.index]
    years = range(FIRST_YEAR, LAST_SETTLEMENT + 1)
    missing = [y for y in years if y not in t20.index or pd.isna(t20[y])]
    if missing:
        raise ValueError(f"{SCIENCE}の決算がない年度がある：{missing}")
    values = t20.loc[list(years)].astype(float)

    budget = sources[BUDGET_SOURCE]
    for year, parts in SCIENCE_BUDGETS.items():
        values[year] = sum(budget.load(key)[column].sum() for key, column in parts)
    key, column = SCIENCE_PREVIOUS
    previous = budget.load(key)[column].sum()
    if previous != values[2025]:
        raise ValueError(
            f"{SCIENCE}の2025年度の予算({values[2025]:,.0f}千円)が、"
            f"2026年度の予算の前年度予算額({previous:,.0f}千円)と一致しない"
        )
    return values.sort_index()


def energy_amounts(sources: Mapping[str, DataSource]) -> pd.Series:
    """エネルギー対策特別会計の歳出(千円)。2002年度までは第8表、2003年度からは第9表から。"""
    stats = sources[STATS_SOURCE]
    t08 = stats.load("t08")
    t08.index = [period.year for period in t08.index]
    t08 = t08.loc[[y for y in t08.index if FIRST_YEAR <= y < ITEMIZED_FROM]]
    check_accounts(t08, "第8表")
    early = t08.loc[:, t08.columns.get_level_values(1).isin(INCLUDED_ACCOUNTS)].sum(axis=1, min_count=1)

    t09 = stats.load("t09")
    rows = {year: (year, SETTLEMENT) for year in range(ITEMIZED_FROM, LAST_SETTLEMENT + 1)}
    rows.update({year: (year, kind) for year, kind in BUDGET_KINDS.items()})
    t09.index = pd.MultiIndex.from_tuples([(period.year, kind) for period, kind in t09.index])
    missing = [label for label in rows.values() if label not in t09.index]
    if missing:
        raise ValueError(f"第9表に行がない：{missing}")
    t09 = t09.loc[list(rows.values())]
    t09.index = list(rows)
    check_accounts(t09, "第9表")
    items = t09.columns.get_level_values(2)
    keep = (
        t09.columns.get_level_values(1).isin(INCLUDED_ACCOUNTS)
        & ~items.str.endswith(TRANSFER_SUFFIX)
        & (items != RESERVE)
    )
    late = t09.loc[:, keep].sum(axis=1, min_count=1)

    values = pd.concat([early, late])
    expected = list(range(FIRST_YEAR, LAST_YEAR + 1))
    if values.index.tolist() != expected or values.isna().any():
        raise ValueError(f"エネルギー対策特別会計の歳出が{FIRST_YEAR}〜{LAST_YEAR}年度でそろわない")
    return values


def check_accounts(frame: pd.DataFrame, what: str) -> None:
    """合算する勘定にも除く勘定にもない勘定に、値がないことを確かめる。"""
    accounts = frame.columns.get_level_values(1)
    unknown = ~accounts.isin(INCLUDED_ACCOUNTS | EXCLUDED_ACCOUNTS)
    with_values = frame.loc[:, unknown].notna().any()
    names = sorted({column[1] or "(勘定なし)" for column in with_values[with_values].index})
    if names:
        raise ValueError(f"{what}に、扱いを決めていない勘定がある：{', '.join(names)}")
