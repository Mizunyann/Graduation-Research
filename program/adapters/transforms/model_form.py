"""モデルに入れる形にする部品(Research-Spec.md 2章の前処理の6.・7.、6.1節、6.3節)。

application の preprocess が全変数に対して呼ぶ。forecast でも、予測期間のダミー変数を作るのに用いる。
"""

import numpy as np
import pandas as pd

from core.dummies import Dummy


def log100(series: pd.Series) -> pd.Series:
    """自然対数の100倍にする。0以下の値や欠けた値があればエラーにする。"""
    if series.isna().any():
        raise ValueError(f"{series.name}: 欠けた値がある")
    if (series <= 0).any():
        raise ValueError(f"{series.name}: 0以下の値があり、対数をとれない")
    return 100 * np.log(series)


def dummy_series(dummy: Dummy, index: pd.PeriodIndex) -> pd.Series:
    """ダミー変数の0/1の系列。dummy.quarter だけ1、ほかは0とする。

    index に dummy.quarter がなければ、すべて0になる(予測期間など)。
    """
    if index.freqstr != dummy.quarter.freqstr:
        raise ValueError(f"{dummy.spec.name}: 四半期の索引に限る")
    return pd.Series((index == dummy.quarter).astype(int), index=index, name=dummy.spec.name)
