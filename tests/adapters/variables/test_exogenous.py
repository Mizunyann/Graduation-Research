"""外生変数のプラグイン(adapters/variables/exogenous/)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from adapters.variables.exogenous.foreign_gdp import (
    EXPORT_CODES,
    WEO_CODES,
    ForeignGdp,
    china_index_from_yoy,
    eu_level,
    export_weights,
    weighted_growth,
)
from adapters.variables.exogenous.oil import BARRELS_PER_KILOLITER, Oil
from adapters.variables.exogenous.ust10y import Ust10y
from application.ports import SeasonalAdjustment
from core.period import quarters
from core.timeline import FULL_SAMPLE
from fakes import FakeDataSource

HORIZON = quarters("2026Q3", "2027Q1")


def ust_sources():
    days = pd.period_range("2026-01-01", "2026-06-30", freq="D")
    daily = pd.DataFrame({"RIFLGFCY10_N.B": np.where(days.quarter == 1, 4.0, 4.4)}, index=days)
    daily.iloc[0] = np.nan  # 祝日
    outlook = pd.DataFrame({"10-Year Treasury note": [3.9, 4.0, 4.1, 4.3, 4.2]}, index=quarters("2026Q1", "2027Q1"))
    return {
        "frb_h15": FakeDataSource("frb_h15", {"ust10y": daily}),
        "cbo": FakeDataSource("cbo", {"projections": outlook}),
    }


def test_ust10y_history_is_three_month_mean():
    history = Ust10y().build_history(ust_sources())
    assert history.name == "ust10y"
    assert history.tolist() == pytest.approx([4.0, 4.4])


def test_ust10y_future_shifts_outlook_to_match_last_actual():
    sources = ust_sources()
    history = Ust10y().build_history(sources)
    future = Ust10y().build_future(history, sources, HORIZON)
    # 2026Q2 の見通し4.0 と実績4.4 の差0.4 を、どの期にも足す
    assert future.index.equals(HORIZON)
    assert future.tolist() == pytest.approx([4.5, 4.7, 4.6])


def oil_sources():
    months = pd.period_range("2025-01", "2026-06", freq="M")
    kl = 1_000_000.0
    dollars_per_barrel = [60.0] * 15 + [90.0] * 3  # 2025年と2026Q1 は60、2026Q2 は90
    usdjpy = [150.0] * len(months)
    thousand_yen = [p * BARRELS_PER_KILOLITER * fx * kl / 1000 for p, fx in zip(dollars_per_barrel, usdjpy)]
    trade = pd.DataFrame({("30301", "数量"): [kl] * len(months), ("30301", "金額"): thousand_yen}, index=months)
    trade.columns = pd.MultiIndex.from_tuples(trade.columns, names=["code", "measure"])
    fx = pd.DataFrame({"FXERM07": usdjpy, "FXERM08": usdjpy}, index=months)
    apsp = pd.DataFrame({"POILAPSP": [50.0, 60.0, 54.0]}, index=pd.period_range("2025", "2027", freq="Y"))
    return {
        "customs": FakeDataSource("customs", {"d61ma": trade}),
        "boj": FakeDataSource("boj", {"FM08": fx}),
        "imf_weo": FakeDataSource("imf_weo", {"apsp": apsp}),
    }


def test_oil_history_converts_yen_per_kl_to_dollars_per_barrel():
    history = Oil().build_history(oil_sources())
    assert history.name == "oil"
    assert history.index.equals(quarters("2025Q1", "2026Q2"))
    assert history.tolist() == pytest.approx([60.0] * 5 + [90.0])


def test_oil_future_matches_apsp_growth_on_annual_average():
    sources = oil_sources()
    history = Oil().build_history(sources)
    horizon = quarters("2026Q3", "2028Q1")
    future = Oil().build_future(history, sources, horizon)
    assert future.index.equals(horizon) and future.name == "oil"
    target_2026 = 60 * 1.2  # APSP の2026年の伸び率 +20%
    assert (60 + 90 + future["2026Q3"] + future["2026Q4"]) / 4 == pytest.approx(target_2026)
    assert future["2027Q1":"2027Q4"].mean() == pytest.approx(target_2026 * 0.9)  # 2027年 −10%


# ---------------------------------------------------------------------------
# 輸出ウエイトで加重した海外の実質GDP
# ---------------------------------------------------------------------------


def test_china_index_goes_back_with_yoy_from_base_year():
    yoy = pd.Series(10.0, index=quarters("1995Q1", "2010Q4"))
    index = china_index_from_yoy(yoy)
    assert index.index.equals(quarters("1994Q1", "2010Q4"))
    assert index["2010Q1":"2010Q4"].tolist() == [100.0] * 4
    assert index["2009Q3"] == pytest.approx(100 / 1.1)
    assert index["1994Q1"] == pytest.approx(100 / 1.1**16)


def test_china_index_rejects_missing_yoy():
    yoy = pd.Series(10.0, index=quarters("1995Q1", "2010Q4")).drop(pd.Period("2001Q2", "Q-DEC"))
    with pytest.raises(ValueError):
        china_index_from_yoy(yoy)


def test_eu_is_extended_back_with_four_countries():
    def frame(key, values, start):
        return pd.DataFrame({key: values}, index=pd.period_range(start, periods=len(values), freq="Q-DEC"))

    eurostat = FakeDataSource(
        "eurostat",
        {
            "EU27": frame("EU27_2020", [200.0, 210.0], "1995Q1"),
            "DE": frame("DE", [40.0, 50.0, 60.0], "1994Q3"),
            "FR": frame("FR", [10.0, 10.0, 10.0], "1994Q3"),
            "FI": frame("FI", [0.0, 0.0, 0.0], "1994Q3"),
            "SE": frame("SE", [0.0, 0.0, 0.0], "1994Q3"),
        },
    )
    level = eu_level({"eurostat": eurostat})
    # 4か国の合計は 50 → 60 → 70。1995Q1 の EU27(200)から、その比で後ろへ延ばす
    assert level.index.equals(quarters("1994Q3", "1995Q2"))
    assert level.tolist() == pytest.approx([200 * 50 / 70, 200 * 60 / 70, 200.0, 210.0])


def test_weighted_growth_redistributes_missing_regions_and_caps_weight_year():
    periods = quarters("2025Q4", "2026Q1")
    growth = {"A": pd.Series([1.0, 1.0], index=periods), "B": pd.Series([3.0], index=periods[:1])}
    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[2025])
    result = weighted_growth(growth, weights, periods)
    assert result["2025Q4"] == pytest.approx(2.0)
    assert result["2026Q1"] == pytest.approx(1.0)  # B に値がなく、2026年は2025年の重み


def test_export_weights_sum_eu27_codes():
    columns = pd.MultiIndex.from_tuples(
        [("Total", "")] + [(code, code) for codes in EXPORT_CODES.values() for code in codes],
        names=["code", "name"],
    )
    table = pd.DataFrame(1.0, index=pd.period_range("2025", "2025", freq="Y"), columns=columns)
    weights = export_weights({"customs": FakeDataSource("customs", {"d42ca001": table})})
    assert weights.loc[2025].sum() == pytest.approx(1.0)
    assert weights.loc[2025, "EU"] == pytest.approx(27 * weights.loc[2025, "USA"])


def foreign_sources():
    """どの国・地域の水準も一定の伸び(前期比 1%)で伸びる見本。"""
    def level(key, start="1993Q1", end="2026Q2"):
        index = quarters(start, end)
        return pd.DataFrame({key: 100 * 1.01 ** np.arange(len(index))}, index=index)

    china = pd.DataFrame(
        {"GY": 100 * (1.01**4 - 1), "G1": 1.0}, index=quarters("1993Q1", "2026Q2")
    )
    customs_columns = pd.MultiIndex.from_tuples(
        [("Total", "")] + [(code, code) for codes in EXPORT_CODES.values() for code in codes],
        names=["code", "name"],
    )
    customs = pd.DataFrame(1.0, index=pd.period_range("1994", "2025", freq="Y"), columns=customs_columns)
    years = pd.period_range("1994", "2031", freq="Y")
    weo = pd.DataFrame({code: 4.0 for code in WEO_CODES.values()}, index=years)
    return {
        "oecd_qna": FakeDataSource("oecd_qna", {code: level("LA") for code in ("USA", "GBR", "KOR", "IDN")} | {"CHN": china}),
        "eurostat": FakeDataSource(
            "eurostat", {"EU27": level("EU27_2020", "1995Q1")} | {k: level(k) for k in ("DE", "FR", "FI", "SE")}
        ),
        "dgbas": FakeDataSource("dgbas", {"gdp": level("GDP")}),
        "singstat": FakeDataSource("singstat", {"M015662": level("GDP")}),
        "imf_qnea": FakeDataSource("imf_qnea", {"PHL": level("PHL", end="2026Q1"), "THA": level("THA", "2003Q1")}),
        "dosm": FakeDataSource("dosm", {"gdp": level("GDP", "2015Q1")}),
        "customs": FakeDataSource("customs", {"d42ca001": customs}),
        "imf_weo": FakeDataSource("imf_weo", {"gdp": weo}),
    }


def identity_adjust(series):
    return SeasonalAdjustment(adjusted=series, qs_pvalue=0.0, arima_model="(0 1 1)(0 1 1)", log_transform=True, outliers=())


def test_foreign_gdp_history_and_components():
    plugin = ForeignGdp(seasonal_adjust=identity_adjust)
    history = plugin.build_history(foreign_sources())
    assert history.name == "foreign_gdp"
    assert history.index.equals(FULL_SAMPLE) and history.iloc[0] == 100.0
    assert set(plugin.component_adjustments) == {"PHL", "CHN"}
    assert plugin.component_adjustments["CHN"].adjusted.index[-1] == pd.Period("2010Q4", "Q-DEC")
    # 見本では、タイは2003Q1から、マレーシアは2015Q1から、フィリピンは2026Q1まで。ベトナムは系列がない
    excluded = plugin.excluded_components
    assert list(excluded.columns) == ["タイ", "マレーシア", "ベトナム", "フィリピン"]
    assert excluded["タイ"].dropna().index[-1] == pd.Period("2003Q1", "Q-DEC")  # 前期比は2003Q2から
    assert excluded["マレーシア"].dropna().index[-1] == pd.Period("2015Q1", "Q-DEC")
    assert excluded["ベトナム"].notna().sum() == len(FULL_SAMPLE) - 1
    assert excluded["フィリピン"].dropna().index.tolist() == [pd.Period("2026Q2", "Q-DEC")]
    assert excluded.loc["1994Q2", "ベトナム"] == pytest.approx(1 / 38)  # 見本の輸出は38の国コードごとに同じ額
    # 中国以外はどれも前期比1%。2011年以降は中国も1%なので、合成も1%になる
    growth = 100 * np.log(history).diff()
    assert growth["2012Q1":].tolist() == pytest.approx([100 * np.log(1.01)] * len(growth["2012Q1":]))


def test_foreign_gdp_future_excludes_regions_without_last_actual():
    sources = foreign_sources()
    plugin = ForeignGdp(seasonal_adjust=identity_adjust)
    history = plugin.build_history(sources)
    horizon = quarters("2026Q3", "2032Q1")
    future = plugin.build_future(history, sources, horizon)
    assert future.index.equals(horizon) and future.name == "foreign_gdp"
    assert (future > history.iloc[-1]).all()
