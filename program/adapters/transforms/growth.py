"""年ごとの伸び率から四半期の値を作る(Research-Spec.md 6.3節「年ごとの伸び率から四半期の値を作る方法」)。

外生変数の未来の値を作るときに、変数のプラグインが呼ぶ(原油価格、海外の実質GDP)。
"""

import numpy as np
import pandas as pd

from core.period import QUARTER_FREQ

QUARTERS_PER_YEAR = 4


def interpolate_annual_growth(
    history: pd.Series,
    growth: pd.Series,
    horizon: pd.PeriodIndex,
) -> pd.Series:
    """年平均の伸び率が見通しと一致するように、最後の実績からなめらかにつないで四半期の値を作る。

    1. 年平均の目標を作る。horizon が始まる年の前の年の目標は、その年の4つの四半期の実績の平均とし、
       その後の年は、前の年の目標に (1 + g_y/100) を掛ける。
    2. 見通しのある年の四半期の値 q_t を、隣り合う四半期の差の2乗の和 Σ(q_t − q_{t−1})² が最も小さく
       なるように決める(デントン法。補助系列を一定とみなした形)。最後の実績の値は動かさない。
       各年の4つの四半期の平均を、その年の目標に一致させる(horizon が始まる年は、その年の実績を含める)。
    3. 見通しの最後の年の次の年(WEO なら2032年)の四半期は、前の四半期の値に (1 + g/100)^(1/4) を
       掛けて伸ばす。g は見通しの最後の年の伸び率である。

    Args:
        history: 四半期の実績。horizon が始まる年の前の年の4つの四半期を含み、horizon の直前で終わる。
        growth: 暦年(整数) → 伸び率(%)。
        horizon: 値を作る四半期。history の次の四半期から途切れなく並び、見通しの最後の年の
            次の年より先に出ないものに限る。

    Returns:
        horizon の四半期ちょうどの値。
    """
    last_quarter = history.index[-1]
    if horizon.freqstr != QUARTER_FREQ or len(horizon) == 0:
        raise ValueError("horizon は空でない四半期の並びに限る")
    expected = pd.period_range(last_quarter + 1, periods=len(horizon), freq=QUARTER_FREQ)
    if not horizon.equals(expected):
        raise ValueError(f"horizon が最後の実績の次の四半期({last_quarter + 1})から途切れなく並んでいない")

    rates = {int(year): float(rate) for year, rate in growth.items()}
    first_year = horizon[0].year
    last_year = max(rates)
    if horizon[-1].year > last_year + 1:
        raise ValueError(f"{horizon[-1].year}年は見通しの最後の年({last_year}年)の次の年より先にある")
    missing = [y for y in range(first_year, min(horizon[-1].year, last_year) + 1) if y not in rates]
    if missing:
        raise ValueError(f"{', '.join(map(str, missing))}年の伸び率がない")

    base = history[history.index.year == first_year - 1]
    if len(base) != QUARTERS_PER_YEAR or base.isna().any():
        raise ValueError(f"{first_year - 1}年の4つの四半期の実績がそろっていない")
    targets = {first_year - 1: float(base.mean())}
    for year in range(first_year, last_year + 1):
        targets[year] = targets[year - 1] * (1 + rates[year] / 100)

    solved = horizon[horizon.year <= last_year]
    if len(solved) and solved[-1].quarter != QUARTERS_PER_YEAR:
        raise ValueError(f"horizon が {last_year}年の第4四半期まで届いていない")
    actual_in_first_year = history[history.index.year == first_year]
    values = _denton(float(history.iloc[-1]), solved, targets, actual_in_first_year)

    extended = horizon[horizon.year > last_year]
    value = values[-1] if values else float(history.iloc[-1])
    for _ in extended:
        value *= (1 + rates[last_year] / 100) ** (1 / QUARTERS_PER_YEAR)
        values.append(value)
    return pd.Series(values, index=horizon)


def _denton(
    start: float,
    quarters: pd.PeriodIndex,
    targets: dict[int, float],
    actual_in_first_year: pd.Series,
) -> list[float]:
    """年平均の制約の下で Σ(q_t − q_{t−1})² を最小にする四半期の値(q_0 = start)。

    ラグランジュの未定乗数法の連立方程式を解く。
    """
    n = len(quarters)
    if n == 0:
        return []
    # 差の行列：(q_1 − start), (q_2 − q_1), …
    diff = np.eye(n) - np.eye(n, k=-1)
    offset = np.zeros(n)
    offset[0] = start
    years = sorted(set(quarters.year))
    constraints = np.zeros((len(years), n))
    bounds = np.zeros(len(years))
    for row, year in enumerate(years):
        constraints[row, quarters.year == year] = 1.0
        known = actual_in_first_year.sum() if year == quarters[0].year else 0.0
        bounds[row] = QUARTERS_PER_YEAR * targets[year] - known
    system = np.block(
        [
            [2 * diff.T @ diff, constraints.T],
            [constraints, np.zeros((len(years), len(years)))],
        ]
    )
    rhs = np.concatenate([2 * diff.T @ offset, bounds])
    return np.linalg.solve(system, rhs)[:n].tolist()
