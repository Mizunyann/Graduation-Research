"""内生変数のプラグイン(adapters/variables/endogenous/)のテスト。

偽の取得先に load と同じ形の小さな表を持たせ、四半期へのそろえ方・単位の直し方・名前を確かめる。
"""

import numpy as np
import pandas as pd
import pytest

from adapters.variables.endogenous.boj_share import BojShare
from adapters.variables.endogenous.cpi import Cpi
from adapters.variables.endogenous.debt import Debt
from adapters.variables.endogenous.gdp_deflator import GdpDeflator
from adapters.variables.endogenous.jgb10y import Jgb10y
from adapters.variables.endogenous.neer import Neer
from adapters.variables.endogenous.policy_rate import PolicyRate
from adapters.variables.endogenous.real_gdp import RealGdp
from adapters.variables.endogenous.strategic_capex import (
    GENERAL_PURPOSE,
    TARGET_INDUSTRIES,
    StrategicCapex,
)
from core.period import quarters
from fakes import FakeDataSource

Q = quarters("2020Q1", "2020Q2")
MONTHS = pd.period_range("2020-01", "2020-06", freq="M")


def qe():
    return FakeDataSource(
        "esri_qe",
        {
            "gaku-jk": pd.DataFrame({"GDP": [540000.0, 560000.0]}, index=Q),
            "def-qk": pd.DataFrame({"GDP": [100.5, 101.0]}, index=Q),
        },
    )


def boj():
    pf02 = pd.DataFrame(
        {"PFGD1": [1, 2, 10000000.0, 4, 5, 12000000.0], "PFGD220": [0, 0, 4000000.0, 0, 0, 6000000.0]},
        index=MONTHS,
    )
    return FakeDataSource(
        "boj",
        {
            "PF02": pf02,
            "FM02": pd.DataFrame({"STRACLUCON": [0.1, 0.2, 0.3, -0.1, -0.2, -0.3]}, index=MONTHS),
            "FM09": pd.DataFrame({"FX180110001": [90.0, 100.0, 110.0, 80.0, 80.0, 80.0]}, index=MONTHS),
        },
    )


def jgb():
    days = pd.period_range("2020-01-01", "2020-03-31", freq="D")
    rates = pd.DataFrame({"1年": 0.0, "10年": np.where(days.month == 3, 0.4, 0.1)}, index=days)
    return FakeDataSource("mof_jgb_rates", {"jgbcm_all": rates})


def build(plugin, *sources):
    by_name = {s.name: s for s in sources}
    assert set(plugin.sources) <= set(by_name)
    series = plugin.build_history(by_name)
    assert series.name == plugin.spec.name
    return series


def test_real_gdp_is_quarterly_amount_in_trillion_yen():
    series = build(RealGdp(), qe())
    assert series.tolist() == pytest.approx([135.0, 140.0])  # 10億円・年率 → 兆円・四半期


def test_gdp_deflator_is_used_as_is():
    assert build(GdpDeflator(), qe()).tolist() == [100.5, 101.0]


def test_jgb10y_is_mean_of_all_days_in_quarter():
    series = build(Jgb10y(), jgb())
    days = pd.period_range("2020-01-01", "2020-03-31", freq="D")
    expected = (0.1 * (days.month != 3).sum() + 0.4 * (days.month == 3).sum()) / len(days)
    assert series["2020Q1"] == pytest.approx(expected)


def test_debt_is_quarter_end_in_trillion_yen():
    series = build(Debt(), boj())
    assert series.index.equals(Q)
    assert series.tolist() == [1000.0, 1200.0]  # 億円 → 兆円


def test_boj_share_divides_quarter_end_values_in_percent():
    assert build(BojShare(), boj()).tolist() == pytest.approx([40.0, 50.0])


def test_policy_rate_and_neer_are_three_month_means():
    assert build(PolicyRate(), boj()).tolist() == pytest.approx([0.2, -0.2])
    assert build(Neer(), boj()).tolist() == pytest.approx([100.0, 80.0])


def test_cpi_is_three_month_mean_of_unadjusted_index():
    monthly = pd.DataFrame({"0161": [99.0, 100.0, 101.0, 102.0, 102.0, 102.0]}, index=MONTHS)
    series = build(Cpi(), FakeDataSource("estat_cpi", {"cpi": monthly}))
    assert series.tolist() == pytest.approx([100.0, 102.0])


def hojin_table() -> pd.DataFrame:
    """対象の業種がどれも100、ソフトウェアは2001Q3から含む値の1割、はん用機械は2009Q2から100の表。"""
    index = quarters("2000Q1", "2010Q4")
    codes = list(TARGET_INDUSTRIES) + [GENERAL_PURPOSE]
    including = pd.DataFrame(100.0, index=index, columns=codes)
    including.loc[index < pd.Period("2004Q2", "Q-DEC"), "145"] = np.nan  # 電気機械に含まれる
    including.loc[index < pd.Period("2009Q2", "Q-DEC"), GENERAL_PURPOSE] = np.nan
    excluding = including.copy()
    excluding.loc[index >= pd.Period("2001Q3", "Q-DEC")] *= 0.9
    return pd.concat({"040": including, "225": excluding}, axis=1, names=["item", "industry"])


def test_strategic_capex_links_reclassification_and_software():
    series = build(StrategicCapex(), FakeDataSource("estat_hojin", {"capex": hojin_table()}))
    reclassification = 1000 / 1100  # 対象の合計 ÷ (対象の合計＋はん用機械)
    software = 1 / 0.9  # ソフトウェアを含む値 ÷ 除く値
    expected = {
        "2001Q2": 900 * reclassification * software,  # 情報通信機械はまだない(9業種)
        "2001Q3": 900 * reclassification,
        "2004Q1": 900 * reclassification,
        "2004Q2": 1000 * reclassification,
        "2009Q1": 1000 * reclassification,
        "2009Q2": 1000,
    }
    for quarter, value in expected.items():
        assert series[quarter] == pytest.approx(value / 1_000_000), quarter  # 百万円 → 兆円


def test_strategic_capex_rejects_gaps_in_other_industries():
    table = hojin_table()
    table.loc[pd.Period("2005Q3", "Q-DEC"), ("040", "142")] = np.nan
    with pytest.raises(ValueError, match="2005Q3"):
        build(StrategicCapex(), FakeDataSource("estat_hojin", {"capex": table}))


def test_strategic_capex_rejects_missing_link_period():
    table = hojin_table()
    table.loc[pd.Period("2009Q3", "Q-DEC"), ("040", GENERAL_PURPOSE)] = np.nan
    with pytest.raises(ValueError):
        build(StrategicCapex(), FakeDataSource("estat_hojin", {"capex": table}))
