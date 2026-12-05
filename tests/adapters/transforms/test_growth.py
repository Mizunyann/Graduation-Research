"""年ごとの伸び率から四半期の値を作る部品(adapters/transforms/growth.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from adapters.transforms.growth import interpolate_annual_growth
from core.period import quarters

# 2025年の平均100、2026Q1・Q2 の実績は 100 と 140(急騰)
HISTORY = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 140.0], index=quarters("2025Q1", "2026Q2"))
GROWTH = pd.Series({2026: 20.0, 2027: -10.0})
HORIZON = quarters("2026Q3", "2028Q1")


@pytest.fixture
def result():
    return interpolate_annual_growth(HISTORY, GROWTH, HORIZON)


def test_annual_averages_match_targets(result):
    target_2026 = 100 * 1.2
    target_2027 = target_2026 * 0.9
    assert (100 + 140 + result["2026Q3"] + result["2026Q4"]) / 4 == pytest.approx(target_2026)
    assert result["2027Q1":"2027Q4"].mean() == pytest.approx(target_2027)


def test_path_is_smoothest_under_the_constraints(result):
    # 制約を保ったまま少し動かすと、差の2乗の和は大きくなる
    def roughness(values):
        path = np.concatenate([[140.0], values])
        return np.sum(np.diff(path) ** 2)

    solved = result["2026Q3":"2027Q4"].to_numpy()
    for i, j in [(0, 1), (2, 3), (4, 5)]:  # 同じ年の中で足し引きすれば年平均は変わらない
        moved = solved.copy()
        moved[i] += 0.5
        moved[j] -= 0.5
        assert roughness(moved) > roughness(solved)


def test_year_after_the_last_uses_the_last_growth(result):
    assert result["2028Q1"] == pytest.approx(result["2027Q4"] * 0.9**0.25)
    assert result.index.equals(HORIZON)


def test_rejects_horizon_beyond_the_year_after_the_last():
    with pytest.raises(ValueError):
        interpolate_annual_growth(HISTORY, GROWTH, quarters("2026Q3", "2029Q1"))


def test_rejects_missing_year():
    gap = pd.Series({2026: 1.0, 2028: 1.0})
    with pytest.raises(ValueError):
        interpolate_annual_growth(HISTORY, gap, quarters("2026Q3", "2028Q4"))


def test_rejects_incomplete_base_year():
    with pytest.raises(ValueError):
        interpolate_annual_growth(HISTORY["2025Q2":], GROWTH, HORIZON)


def test_horizon_must_follow_history():
    with pytest.raises(ValueError):
        interpolate_annual_growth(HISTORY, GROWTH, quarters("2026Q4", "2027Q4"))
