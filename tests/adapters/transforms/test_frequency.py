"""四半期へのそろえ方(adapters/transforms/frequency.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from adapters.transforms.frequency import (
    annualized_to_quarterly,
    quarter_end,
    quarterly_mean,
    spread_calendar_year,
    spread_fiscal_year,
)
from core.period import quarters


def monthly(start: str, values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="M"), name="x")


def test_quarterly_mean_of_monthly_values():
    result = quarterly_mean(monthly("2020-01", [1, 2, 3, 4, 5, 6]))
    assert result.index.equals(quarters("2020Q1", "2020Q2"))
    assert result.tolist() == [2, 5]
    assert result.name == "x"


def test_quarterly_mean_is_nan_when_a_month_is_missing():
    # 両端の欠けた四半期と、途中で月の欠けた四半期は欠損値になる(落とさない)
    result = quarterly_mean(monthly("2020-02", [2, 3, 4, np.nan, 6, 7, 8, 9]))
    assert result.index.equals(quarters("2020Q1", "2020Q3"))
    assert np.isnan(result["2020Q1"]) and np.isnan(result["2020Q2"])
    assert result["2020Q3"] == 8


def test_quarterly_mean_of_daily_values_averages_all_days():
    days = pd.period_range("2020-01-01", "2020-03-31", freq="D")
    values = pd.Series(1.0, index=days, name="x")
    values["2020-03"] = 4.0  # 3月の31日
    values["2020-01-01"] = np.nan  # 祝日などの値のない日は除く
    result = quarterly_mean(values)
    expected = (1.0 * 30 + 1.0 * 29 + 4.0 * 31) / 90
    assert result["2020Q1"] == pytest.approx(expected)


def test_quarter_end_takes_the_last_month():
    result = quarter_end(monthly("2020-01", [1, 2, 3, 4, 5, np.nan, 7]))
    assert result.index.equals(quarters("2020Q1", "2020Q3"))
    assert result["2020Q1"] == 3
    assert np.isnan(result["2020Q2"]) and np.isnan(result["2020Q3"])


def test_annualized_amount_is_divided_by_four():
    series = pd.Series([400.0, 800.0], index=quarters("2020Q1", "2020Q2"))
    assert annualized_to_quarterly(series).tolist() == [100, 200]


def test_fiscal_year_is_spread_from_q2_to_next_q1():
    result = spread_fiscal_year(pd.Series([4.0, 8.0], index=[2020, 2021], name="x"))
    assert result.index.equals(quarters("2020Q2", "2022Q1"))
    assert result.tolist() == [1, 1, 1, 1, 2, 2, 2, 2]
    assert result.name == "x"


def test_calendar_year_is_spread_from_q1_to_q4():
    result = spread_calendar_year(pd.Series([4.0], index=[2020]))
    assert result.index.equals(quarters("2020Q1", "2020Q4"))
    assert result.tolist() == [1, 1, 1, 1]


def test_years_with_gap_are_rejected():
    with pytest.raises(ValueError):
        spread_fiscal_year(pd.Series([1.0, 2.0], index=[2020, 2022]))


def test_wrong_frequency_is_rejected():
    with pytest.raises(ValueError):
        quarter_end(pd.Series([1.0], index=pd.period_range("2020-01-01", periods=1, freq="D")))
