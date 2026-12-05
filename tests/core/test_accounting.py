"""core/accounting.py のテスト(Research-Spec.md 6.5節、7.6節)。式は手で計算できる小さな数で確かめる。"""

import numpy as np
import pandas as pd
import pytest

from core import accounting as ac
from core.period import quarters


def test_nominal_gdp():
    assert ac.nominal_gdp(500.0, 110.0) == pytest.approx(550.0)


def test_debt_to_gdp_uses_last_four_quarters():
    debt = np.array([0.0, 0.0, 0.0, 400.0, 500.0])
    nominal = np.array([100.0, 100.0, 100.0, 100.0, 150.0])
    ratio = ac.debt_to_gdp(debt, nominal)
    assert np.isnan(ratio[:3]).all()
    np.testing.assert_allclose(ratio[3:], [100.0, 500.0 / 450.0 * 100])
    with pytest.raises(ValueError):
        ac.debt_to_gdp(debt, nominal[:-1])


def test_average_rate_unchanged_without_new_issuance():
    # 借り換えも増加もなければ、金利が変わっても平均利率は変わらない
    assert ac.update_average_rate(1.0, 1000.0, 1000.0, 3.0, 0.0, 100.0, 100.0) == pytest.approx(1.0)
    # 新しく発行する分があっても、金利が同じなら変わらない
    assert ac.update_average_rate(1.0, 1000.0, 1100.0, 1.0, 0.12, 100.0, 100.0) == pytest.approx(1.0)


def test_average_rate_hand_calculation():
    # B = D − S^全：900 → 1000。N = 0.12/4 × 900 + (1000 − 900) = 127、r̄ = 1 + 127/1000 × (3 − 1)
    expected = 1.0 + 127.0 / 1000.0 * 2.0
    assert ac.update_average_rate(1.0, 1000.0, 1100.0, 3.0, 0.12, 100.0, 100.0) == pytest.approx(
        expected
    )


def test_average_rate_ignores_changes_in_bills():
    # 国庫短期証券だけが増えた期は、10年物の金利で発行された分に数えない(借り換えの分だけ動く)
    only_bills = ac.update_average_rate(1.0, 1000.0, 1100.0, 3.0, 0.12, 100.0, 200.0)
    no_change = ac.update_average_rate(1.0, 1000.0, 1000.0, 3.0, 0.12, 100.0, 100.0)
    assert only_bills == pytest.approx(no_change)
    assert only_bills == pytest.approx(1.0 + 0.03 * 2.0)


def test_update_average_rate_works_on_arrays():
    rates = ac.update_average_rate(
        np.array([1.0, 1.0]), 1000.0, np.array([1000.0, 1100.0]), 3.0, 0.12, 100.0, 100.0
    )
    np.testing.assert_allclose(rates, [1.0 + 27.0 / 900.0 * 2.0, 1.0 + 127.0 / 1000.0 * 2.0])


BASE = ac.InterestBase(
    average_rate=1.0,
    refinancing_share=0.12,
    current_account_ratio=0.5,
    bills=50.0,
    fiscal_loans=100.0,
    fx_reserves=200.0,
    exchange_rate=80.0,
    fx_yield=2.0,
    holdings_floor=80.0,
)


def test_net_interest_hand_calculation():
    cost = ac.net_interest(
        debt_prev=1000.0,
        boj_share_prev=50.0,
        rate_prev=1.0,
        policy_rate=0.5,
        exchange_rate_prev=100.0,
        base=BASE,
    )
    bonds = (0.5 * 1000.0 - 50.0) * 0.01 / 4  # ①a 日銀以外が持つ債務から国庫短期証券を除いた分
    bills = 50.0 * 0.005 / 4  # ①b 国庫短期証券 × t 期の政策金利
    reserves = 0.5 * 0.5 * 1000.0 * 0.005 / 4  # ② K = k × 日銀保有割合 × D
    fx = 200.0 * 80.0 / 100.0  # 円高(値が大きい)で外貨準備の円建ての額が減る
    assets = (100.0 * 0.01 + fx * 0.02) / 4  # ③
    assert cost.bonds == pytest.approx(bonds)
    assert cost.bills == pytest.approx(bills)
    assert cost.reserves == pytest.approx(reserves)
    assert cost.assets == pytest.approx(assets)
    assert cost.total == pytest.approx(bonds + bills + reserves - assets)


def test_net_liabilities_hand_calculation():
    # (1 − 0.5) × 1000 + K(0.5 × 0.5 × 1000) − L(100) − F(200 × 80/100)
    expected = 500.0 + 250.0 - 100.0 - 160.0
    assert ac.net_liabilities(1000.0, 50.0, 100.0, BASE) == pytest.approx(expected)


def test_effective_rate_weights_quarters_by_liabilities():
    periods = quarters("2027Q2", "2028Q1")  # 2027年度の4期
    interest = np.array([1.0, 2.0, 3.0, 4.0])
    liabilities = np.array([400.0, 400.0, 500.0, 700.0])
    years, rate = ac.effective_rate(interest, liabilities, periods)
    assert list(years) == [2027]
    # 合計10 ÷ 平均500 × 100 = 2%
    np.testing.assert_allclose(rate, [2.0])


def test_nominal_growth():
    np.testing.assert_allclose(ac.nominal_growth(np.array([500.0, 510.0, 520.2])), [2.0, 2.0])


def test_fiscal_year_totals_keeps_complete_years_only():
    periods = quarters("2026Q3", "2028Q2")  # 2026年度は3期、2027年度は4期、2028年度は1期
    values = np.arange(1.0, 9.0)
    years, totals = ac.fiscal_year_totals(values, periods)
    assert list(years) == [2027]
    np.testing.assert_allclose(totals, [4.0 + 5.0 + 6.0 + 7.0])
    with pytest.raises(ValueError):
        ac.fiscal_year_totals(values[:-1], periods)


def test_ratio_definitions():
    assert ac.ratio_to_gdp(5.0, 500.0) == pytest.approx(1.0)
    # (借換債 − 割引短期国債の発行額) ÷ (普通国債 − 割引短期国債の残高)
    assert ac.refinancing_share(150.0, 60.0, 1050.0, 50.0) == pytest.approx(0.09)
    assert ac.current_account_ratio(250.0, 50.0, 1000.0) == pytest.approx(0.5)
    assert ac.fx_yield(4.0, 200.0) == pytest.approx(2.0)
    assert ac.tax_ratio(80.0, 600.0) == pytest.approx(80.0 / 600.0)


def test_accounting_gap_is_zero_when_scenarios_agree():
    step = ac.accounting_gap(0.0, 0.0, 0.0, 0.0, 0.0, tax_to_gdp=0.13, e0=1.0, e1=0.5)
    assert (step.gap, step.spending, step.tax, step.interest) == (pytest.approx(0.0),) * 4


def test_accounting_gap_hand_calculation():
    # Δ = 2 + 10 − 0.1 × (1.0 × 20 + 0.5 × 8) + 0.3
    step = ac.accounting_gap(2.0, 10.0, 20.0, 8.0, 0.3, tax_to_gdp=0.1, e0=1.0, e1=0.5)
    assert step.gap == pytest.approx(2.0 + 10.0 - 0.1 * (20.0 + 4.0) + 0.3)
    # 内訳：上乗せ支出・税収の増加・利払いの増加。前の期の値に足し引きすると gap になる
    assert (step.spending, step.tax, step.interest) == (10.0, pytest.approx(2.4), 0.3)
    assert step.gap == pytest.approx(2.0 + step.spending - step.tax + step.interest)
    assert ac.debt_b(1000.0, step.gap) == pytest.approx(1000.0 + step.gap)


def test_tax_hike_fiscal_years_match_spec():
    # Research-Spec.md 7.6節：2019年度は10月の引き上げで、2020年度にも1を置く【規則】
    assert ac.tax_hike_fiscal_years() == {
        "tax_hike_1997": (1997,),
        "tax_hike_2014": (2014,),
        "tax_hike_2019": (2019, 2020),
    }


def test_rescale_elasticity_keeps_ratio():
    e0, e1 = ac.rescale_elasticity(0.9, 0.6, 1.0)
    assert e0 + e1 == pytest.approx(1.0)
    assert e0 / e1 == pytest.approx(0.9 / 0.6)
    with pytest.raises(ValueError):
        ac.rescale_elasticity(0.5, -0.5, 1.0)


def test_holdings_floor_ratio_takes_quarter_end_minimum():
    months = pd.period_range("2010-10", "2011-03", freq="M")
    holdings = pd.Series([70.0, 60.0, 61.0, 60.0, 50.0, 70.0], index=months)
    banknotes = pd.Series([80.0, 80.0, 82.0, 80.0, 80.0, 80.0], index=months)
    # 四半期末(12月・3月)だけで比べる。11月・2月の低い値は数えない
    assert ac.holdings_floor_ratio(holdings, banknotes) == pytest.approx(61.0 / 82.0)
    with pytest.raises(ValueError, match="四半期末"):
        ac.holdings_floor_ratio(holdings.iloc[:2], banknotes.iloc[:2])


def test_clip_boj_share_between_floor_and_100():
    # 下限 = 100 × 80 ÷ 1000 = 8%
    assert ac.boj_share_floor(1000.0, 80.0) == pytest.approx(8.0)
    np.testing.assert_allclose(
        ac.clip_boj_share(np.array([-5.0, 5.0, 37.0, 100.0, 120.0]), 1000.0, 80.0), [8, 8, 37, 100, 100]
    )
    # 債務残高が大きいほど、下限の割合は低い(日銀が少なくとも持つ額は同じ)
    np.testing.assert_allclose(ac.clip_boj_share(np.array([5.0, 5.0]), np.array([1000.0, 2000.0]), 80.0), [8, 5])
    assert ac.clip_boj_share(37.0, 1000.0, 80.0) == 37.0
