"""検証の評価指標とランダムウォークの予測分布(Research-Spec.md 4章の3.・4.)。

どの関数も数値の配列だけを受け取って返す。乱数は使わない(ランダムウォークの経路を乱数で
作るのは adapters/models/random_walk.py)。どの起点・期先・変数の値を渡すかは validate が決める。
"""

from collections.abc import Collection, Mapping

import numpy as np

# ---------------------------------------------------------------------------
# 1つの予測(起点・期先・変数)の指標
# ---------------------------------------------------------------------------


def crps(paths: np.ndarray, actual: np.ndarray | float, axis: int = -1) -> np.ndarray:
    """CRPS(4章の3.)。paths の axis の軸が経路 x_1, …, x_N で、actual が実績 y。

    CRPS = (1/N)Σ|x_n − y| − (1/(2N²))ΣΣ|x_n − x_m|。2つ目の項の2重和は、小さい順に
    並べた x_(1) ≤ … ≤ x_(N) を使って ΣΣ|x_n − x_m| = 2Σ_i (2i − N − 1) x_(i) と計算する
    (N 個どうしの差をすべて作ると N² になるため。並べ替えなら N log N)。

    Returns:
        paths から axis の軸を除いた形の配列。actual はその形に広げられるものとする。
    """
    x = np.sort(np.moveaxis(np.asarray(paths, dtype=float), axis, -1), axis=-1)
    n = x.shape[-1]
    if n == 0:
        raise ValueError("経路が0本")
    y = np.asarray(actual, dtype=float)
    spread = np.abs(x - y[..., None]).mean(axis=-1)
    weights = 2 * np.arange(1, n + 1) - n - 1
    # (1/(2N²)) × 2Σ_i (2i − N − 1) x_(i)
    width = (x * weights).sum(axis=-1) / n**2
    return spread - width


def median_error(paths: np.ndarray, actual: np.ndarray | float, axis: int = -1) -> np.ndarray:
    """予測分布の中央値 − 実績(符号つき)。二乗して RMSE のもとにする(4章の3.)。"""
    return np.median(paths, axis=axis) - np.asarray(actual, dtype=float)


def covered_90(paths: np.ndarray, actual: np.ndarray | float, axis: int = -1) -> np.ndarray:
    """実績が予測分布の90%区間(5%点以上95%点以下)に入ったか(4章の3.)。

    分位点は numpy の既定(線形補間)で求める。経路は1万本を超えるため、隣り合う値の間隔は
    予測分布の標準偏差の千分の数ほどしかなく、補間の仕方は入ったかどうかの判定にほぼ効かない。
    """
    low, high = np.quantile(paths, [0.05, 0.95], axis=axis)
    y = np.asarray(actual, dtype=float)
    return (low <= y) & (y <= high)


# ---------------------------------------------------------------------------
# 多くの予測をまとめた指標
# ---------------------------------------------------------------------------


def rmse(errors: np.ndarray) -> float:
    """RMSE。errors のすべての値(median_error の値)の二乗の平均の平方根。"""
    e = np.asarray(errors, dtype=float)
    if e.size == 0:
        raise ValueError("誤差が0個")
    return float(np.sqrt(np.mean(e**2)))


def relative(model: np.ndarray, benchmark: np.ndarray) -> float:
    """相対値。model と benchmark をそれぞれ平均してから割る(4章の4.の2.)。

    1つ1つの予測ごとに割ると、benchmark がたまたま小さい予測で値が極端に大きくなるため。
    相対CRPS は relative(モデルの CRPS, ランダムウォークの CRPS) で求める。相対RMSE は
    rmse(モデルの誤差) / rmse(ランダムウォークの誤差) であり、二乗誤差で言えば
    √relative(モデルの二乗誤差, ランダムウォークの二乗誤差) に当たる。
    """
    m = np.asarray(model, dtype=float)
    b = np.asarray(benchmark, dtype=float)
    if m.shape != b.shape:
        raise ValueError(f"model と benchmark の形が違う: {m.shape} と {b.shape}")
    if m.size == 0:
        raise ValueError("値が0個")
    denominator = b.mean()
    if denominator <= 0:
        raise ValueError(f"benchmark の平均が正でない: {denominator}")
    return float(m.mean() / denominator)


def candidate_score(relative_crps: Mapping[str, float], targets: Collection[str]) -> float:
    """候補の点数。目的変数ごとの相対CRPS の平均で、小さいほどよい(4章の4.の3.)。

    Args:
        relative_crps: 変数の名前ごとの相対CRPS。
        targets: 目的変数(VariableSpec.is_target が真のもの)の名前。
    """
    if not targets:
        raise ValueError("目的変数がない")
    if set(relative_crps) != set(targets):
        raise ValueError(
            f"相対CRPS の変数 {sorted(relative_crps)} が目的変数 {sorted(targets)} と一致しない"
        )
    return float(np.mean([relative_crps[name] for name in targets]))


# ---------------------------------------------------------------------------
# ランダムウォークの予測分布(4章の3.)
# ---------------------------------------------------------------------------


def step_sd(history: np.ndarray) -> float:
    """1期ごとの変化の標本標準偏差 s(n−1 で割る)。

    history は推定に使う期間(1994Q1〜起点)の値を古い順に並べたもの。モデルと同じく、
    起点までのデータだけを使う。
    """
    h = np.asarray(history, dtype=float)
    if h.ndim != 1:
        raise ValueError(f"history は1次元とする: {h.shape}")
    if len(h) < 3:
        raise ValueError(f"変化の標準偏差には3期以上の値が要る: {len(h)}期")
    if not np.all(np.isfinite(h)):
        raise ValueError("history に欠損か無限大がある")
    return float(np.std(np.diff(h), ddof=1))


def random_walk_distribution(
    history: np.ndarray, horizon: int | np.ndarray
) -> tuple[float, np.ndarray]:
    """h 期先の予測分布(正規分布)の平均と標準偏差。

    平均は何期先でも起点の実績値(history の最後の値)、標準偏差は √h·s(s は step_sd)。
    ランダムウォークの RMSE には、この平均(起点の実績値)をそのまま予測値として使う。

    Returns:
        (平均, 標準偏差)。標準偏差は horizon と同じ形。
    """
    h = np.asarray(horizon)
    if np.any(h < 1):
        raise ValueError(f"期先は1以上とする: {horizon}")
    s = step_sd(history)
    return float(np.asarray(history, dtype=float)[-1]), np.sqrt(h) * s
