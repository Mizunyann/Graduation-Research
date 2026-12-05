"""core/drivers.py：VARだけで求めた債務残高の差が大きくなる理由の確かめの式。"""

import numpy as np
import pandas as pd
import pytest

from core import drivers


def _quarters(start: str, n: int) -> pd.PeriodIndex:
    return pd.period_range(start, periods=n, freq="Q")


def test_years_selects_calendar_years_inclusive():
    index = _quarters("2019Q3", 8)  # 2019Q3〜2021Q2
    mask = drivers.years(index, 2020, 2020)
    assert list(index[mask].astype(str)) == ["2020Q1", "2020Q2", "2020Q3", "2020Q4"]


def test_to_yen_splits_level_difference_by_share():
    contributions = pd.Series({"a": 3.0, "b": 1.0, "c": -1.0})
    yen = drivers.to_yen(contributions, 30.0)
    assert yen.to_dict() == pytest.approx({"a": 30.0, "b": 10.0, "c": -10.0})
    assert yen.sum() == pytest.approx(30.0)


def test_to_yen_rejects_zero_total():
    with pytest.raises(ValueError):
        drivers.to_yen(pd.Series({"a": 1.0, "b": -1.0}), 10.0)


def test_per_yen_divides_by_addon_total():
    out = drivers.per_yen({"g1": 32.0, "g2": 9.0}, {"g1": 10.0, "g2": 9.0})
    assert out.to_dict() == pytest.approx({"g1": 3.2, "g2": 1.0})


@pytest.mark.parametrize("totals", [{}, {"g1": 0.0}, {"g1": -1.0}])
def test_per_yen_rejects_missing_or_non_positive_total(totals):
    with pytest.raises(ValueError):
        drivers.per_yen({"g1": 1.0}, totals)


def test_period_means_averages_each_period():
    index = _quarters("2020Q1", 8)  # 2020・2021年
    terms = pd.DataFrame({"a": np.arange(8.0), "b": np.ones(8)}, index=index)
    out = drivers.period_means(terms, {"前": (2020, 2020), "後": (2021, 2021)})
    assert list(out.columns) == ["前", "後"]
    assert out.loc["a"].tolist() == pytest.approx([1.5, 5.5])
    assert out.loc["b"].tolist() == pytest.approx([1.0, 1.0])


def test_period_means_rejects_empty_period():
    terms = pd.DataFrame({"a": [1.0]}, index=_quarters("2020Q1", 1))
    with pytest.raises(ValueError):
        drivers.period_means(terms, {"空": (1990, 1991)})


def test_remainder_subtracts_other_terms():
    index = _quarters("2020Q1", 2)
    terms = pd.DataFrame({"t": [1.0, 2.0], "o1": [0.5, -1.0], "o2": [0.25, 0.0]}, index=index)
    change = pd.Series([2.0, 1.0], index=index)
    rest = drivers.remainder(change, terms, "t")
    assert rest.tolist() == pytest.approx([1.25, 2.0])


def test_remainder_rejects_unknown_target():
    terms = pd.DataFrame({"a": [1.0]}, index=_quarters("2020Q1", 1))
    with pytest.raises(ValueError):
        drivers.remainder(pd.Series([1.0], index=terms.index), terms, "x")


def test_refit_recovers_coefficient_without_noise():
    index = _quarters("2019Q1", 12)
    x = pd.Series(np.linspace(-3.0, 4.0, 12), index=index)
    rest = 0.25 * x
    assert drivers.refit(x, rest) == pytest.approx(0.25)
    assert drivers.refit(x, rest, (2020, 2020)) == pytest.approx(0.25)


def test_refit_excludes_period():
    index = _quarters("2020Q1", 8)
    x = pd.Series([1.0] * 4 + [2.0] * 4, index=index)
    rest = pd.Series([1.0] * 4 + [10.0] * 4, index=index)
    # 2021年を外すと、2020年だけ(係数1)
    assert drivers.refit(x, rest, (2021, 2021)) == pytest.approx(1.0)
    assert drivers.refit(x, rest) == pytest.approx((4 * 1.0 + 4 * 20.0) / (4 + 16))


def test_yearly_contributions_sum_to_refit_coefficient():
    index = _quarters("2019Q1", 12)
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=12), index=index)
    rest = pd.Series(rng.normal(size=12), index=index)
    out = drivers.yearly_contributions(x, rest)
    assert list(out.index) == [2019, 2020, 2021]
    assert out["share"].sum() == pytest.approx(100.0)
    assert out["contribution"].sum() / float(x @ x) == pytest.approx(drivers.refit(x, rest))
    assert out.loc[2020, "mean"] == pytest.approx(x.iloc[4:8].mean())


def test_benchmark_divides_posterior_mean():
    assert drivers.benchmark(0.0039, 3.25) == pytest.approx(0.0012)
    with pytest.raises(ValueError):
        drivers.benchmark(0.0039, 0.0)
