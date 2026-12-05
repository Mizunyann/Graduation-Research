"""core/period.py のテスト。四半期と年度の決まり(Research-Spec.md 3章、5章)。"""

import pandas as pd
import pytest

from core.period import (
    QUARTER_FREQ,
    fiscal_year,
    fiscal_year_quarters,
    fiscal_years,
    quarter,
    quarters,
)


def test_quarter_is_calendar_quarter():
    q = quarter("2026Q3")
    assert q.freqstr == QUARTER_FREQ
    assert (q.year, q.quarter) == (2026, 3)


@pytest.mark.parametrize(
    ("label", "expected"),
    [("2026Q1", 2025), ("2026Q2", 2026), ("2026Q4", 2026), ("2027Q1", 2026)],
)
def test_fiscal_year(label, expected):
    # 年度 t は t年Q2〜t+1年Q1。Q1 は前の年の年度に入る
    assert fiscal_year(quarter(label)) == expected


def test_fiscal_years_matches_one_by_one():
    index = quarters("2025Q1", "2028Q4")
    assert list(fiscal_years(index)) == [fiscal_year(q) for q in index]


def test_fiscal_year_quarters():
    assert list(fiscal_year_quarters(2026)) == list(quarters("2026Q2", "2027Q1"))


def test_rejects_non_quarterly_values():
    with pytest.raises(ValueError):
        fiscal_year(pd.Period("2026-04", freq="M"))
    with pytest.raises(ValueError):
        fiscal_years(pd.period_range("2026-01", "2026-12", freq="M"))
