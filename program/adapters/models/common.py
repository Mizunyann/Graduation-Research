"""予測の手法(Bayesian VAR とランダムウォーク)が共通に使う処理。"""

from collections.abc import Mapping

import pandas as pd


def future_index(futures: Mapping[str, pd.DataFrame], history: pd.PeriodIndex) -> pd.PeriodIndex:
    """予測の期間。すべてのシナリオで同じで、推定の期間の次の期から切れ目なく続くことを確かめる。

    FittedModel.simulate が受け取る futures の前提(application/ports.py)を、受け取る側で確かめる。
    """
    if not futures:
        raise ValueError("futures が空")
    indexes = [future.index for future in futures.values()]
    index = indexes[0]
    if any(not other.equals(index) for other in indexes[1:]):
        raise ValueError("シナリオによって予測の期間が違う")
    if len(index) == 0:
        raise ValueError("予測の期間が空")
    expected = pd.period_range(history[-1] + 1, periods=len(index), freq=history.freq)
    if not index.equals(expected):
        raise ValueError(
            f"予測の期間は推定の期間の次の期({expected[0]})から切れ目なく続く必要がある"
        )
    return index
