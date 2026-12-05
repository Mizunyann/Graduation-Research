"""core/metrics.py のテスト。仕様書の式(4章の3.・4.)と手計算の値を正解とする。"""

import math

import numpy as np
import pytest
from scipy.stats import norm

from core.metrics import (
    candidate_score,
    covered_90,
    crps,
    median_error,
    random_walk_distribution,
    relative,
    rmse,
    step_sd,
)


def _crps_double_sum(x: np.ndarray, y: float) -> float:
    """仕様書の式をそのまま2重和で計算したもの。"""
    n = len(x)
    return np.abs(x - y).sum() / n - np.abs(x[:, None] - x[None, :]).sum() / (2 * n**2)


# ---------------------------------------------------------------------------
# crps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 7, 200])
def test_crps_matches_double_sum(n):
    rng = np.random.default_rng(n)
    x = rng.normal(size=n)
    y = 0.3
    assert crps(x, y) == pytest.approx(_crps_double_sum(x, y))


def test_crps_of_single_line_is_absolute_error():
    # 経路がすべて同じ値なら、2つ目の項は0で、誤差の絶対値になる(4章の3.)
    assert crps(np.full(50, 2.0), 3.5) == pytest.approx(1.5)


def test_crps_approaches_normal_formula():
    # N(μ, σ²) の CRPS は σ[z(2Φ(z) − 1) + 2φ(z) − 1/√π]、z = (y − μ)/σ
    mu, sigma, y = 1.0, 2.0, 2.5
    z = (y - mu) / sigma
    exact = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
    x = np.random.default_rng(0).normal(mu, sigma, size=200_000)
    assert crps(x, y) == pytest.approx(exact, rel=1e-2)


def test_crps_along_axis_with_broadcast_actual():
    rng = np.random.default_rng(1)
    paths = rng.normal(size=(30, 3, 2))  # 経路 × 期 × 変数
    actual = rng.normal(size=(3, 2))
    result = crps(paths, actual, axis=0)
    assert result.shape == (3, 2)
    for i in range(3):
        for j in range(2):
            assert result[i, j] == pytest.approx(_crps_double_sum(paths[:, i, j], actual[i, j]))


def test_crps_rejects_no_paths():
    with pytest.raises(ValueError):
        crps(np.empty(0), 0.0)


# ---------------------------------------------------------------------------
# median_error・covered_90
# ---------------------------------------------------------------------------


def test_median_error_is_signed():
    assert median_error(np.array([1.0, 2.0, 9.0]), 3.0) == pytest.approx(-1.0)
    assert median_error(np.array([[1.0, 4.0], [3.0, 6.0]]), np.array([0.0, 1.0]), axis=0).tolist() == [
        2.0,
        4.0,
    ]


def test_covered_90_uses_linear_quantiles_inclusive():
    # 0〜100 の101個なら、5%点は5、95%点は95(線形補間で位置がちょうど整数になる)
    x = np.arange(101.0)
    assert covered_90(x, 5.0)
    assert covered_90(x, 95.0)
    assert covered_90(x, 50.0)
    assert not covered_90(x, 4.9)
    assert not covered_90(x, 95.1)


def test_covered_90_interpolates_between_values():
    # 0〜10 の11個なら、5%点は位置 0.5 で 0.5、95%点は位置 9.5 で 9.5
    x = np.arange(11.0)
    assert not covered_90(x, 0.4)
    assert covered_90(x, 0.5)
    assert covered_90(x, 9.5)
    assert not covered_90(x, 9.6)


def test_covered_90_along_axis():
    paths = np.stack([np.arange(101.0), np.arange(101.0) + 100], axis=1)  # 経路 × 変数
    assert covered_90(paths, np.array([50.0, 50.0]), axis=0).tolist() == [True, False]


# ---------------------------------------------------------------------------
# rmse・relative・candidate_score
# ---------------------------------------------------------------------------


def test_rmse_by_hand():
    assert rmse(np.array([3.0, -4.0])) == pytest.approx(math.sqrt(12.5))
    assert rmse(np.array([[1.0, -1.0], [1.0, -1.0]])) == pytest.approx(1.0)


def test_rmse_rejects_empty():
    with pytest.raises(ValueError):
        rmse(np.empty(0))


def test_relative_averages_before_dividing():
    # 平均してから割る：(1+3)/2 ÷ (1+0.1)/2 ＝ 2/0.55。予測ごとに割った平均(5.5+15)/2 とは違う
    model = np.array([1.0, 3.0])
    benchmark = np.array([1.0, 0.1])
    assert relative(model, benchmark) == pytest.approx(2.0 / 0.55)


@pytest.mark.parametrize(
    "model, benchmark",
    [
        (np.array([1.0, 2.0]), np.array([1.0])),
        (np.empty(0), np.empty(0)),
        (np.array([1.0]), np.array([0.0])),
    ],
)
def test_relative_rejects_bad_input(model, benchmark):
    with pytest.raises(ValueError):
        relative(model, benchmark)


TARGETS = ("real_gdp", "jgb10y", "debt")


def test_candidate_score_is_mean_of_targets():
    score = candidate_score({"real_gdp": 0.8, "jgb10y": 1.1, "debt": 0.5}, TARGETS)
    assert score == pytest.approx(0.8)


@pytest.mark.parametrize(
    "relative_crps",
    [
        {"real_gdp": 0.8, "jgb10y": 1.1},  # 目的変数が足りない
        {"real_gdp": 0.8, "jgb10y": 1.1, "debt": 0.5, "cpi": 0.9},  # 目的変数でないものが混ざる
    ],
)
def test_candidate_score_rejects_mismatch(relative_crps):
    with pytest.raises(ValueError):
        candidate_score(relative_crps, TARGETS)


def test_candidate_score_rejects_no_targets():
    with pytest.raises(ValueError):
        candidate_score({}, ())


# ---------------------------------------------------------------------------
# step_sd・random_walk_distribution
# ---------------------------------------------------------------------------


def test_step_sd_by_hand():
    # 変化は 1, 3, -1。平均1、偏差の二乗の和は 0+4+4=8、n−1=2 で割って4、s=2
    assert step_sd(np.array([0.0, 1.0, 4.0, 3.0])) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "history",
    [np.array([1.0, 2.0]), np.array([1.0, np.nan, 2.0, 3.0]), np.ones((3, 2))],
)
def test_step_sd_rejects_bad_history(history):
    with pytest.raises(ValueError):
        step_sd(history)


def test_random_walk_distribution_by_hand():
    history = np.array([0.0, 1.0, 4.0, 3.0])  # s = 2、起点の実績値は3
    center, sd = random_walk_distribution(history, np.array([1, 4, 9]))
    assert center == 3.0
    assert sd.tolist() == pytest.approx([2.0, 4.0, 6.0])
    _, sd1 = random_walk_distribution(history, 1)
    assert float(sd1) == pytest.approx(2.0)


def test_random_walk_distribution_rejects_horizon_zero():
    with pytest.raises(ValueError):
        random_walk_distribution(np.array([0.0, 1.0, 4.0, 3.0]), 0)
