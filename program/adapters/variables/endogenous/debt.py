"""債務残高(目的変数。Research-Spec.md 6.2節の1.)。

日本銀行「時系列統計データ検索サイト」の政府債務(PF02)の政府債務合計(PFGD1)。財務省
「国債及び借入金並びに政府保証債務現在高」の国債及び借入金の合計と同じ値である。
四半期末の月の値をとり、億円を兆円に直す(3章「周期の統一」)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarter_end
from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "boj"


class Debt(VariablePlugin):
    spec = VariableSpec(
        name="debt",
        label="債務残高",
        role=Role.ENDOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.QS_TEST,
        unit="兆円",
        is_target=True,
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        monthly = sources[SOURCE].load("PF02")["PFGD1"]  # 億円、月末
        return (quarter_end(monthly) / 10000).rename(self.spec.name)
