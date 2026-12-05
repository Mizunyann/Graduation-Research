"""政策金利(Research-Spec.md 6.2節の3.の2.)。

日本銀行の無担保コールレート・オーバーナイト物の月平均(FM02 の STRACLUCON)を、
四半期の3か月の平均にする(3章「周期の統一」)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarterly_mean
from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "boj"


class PolicyRate(VariablePlugin):
    spec = VariableSpec(
        name="policy_rate",
        label="政策金利",
        role=Role.ENDOGENOUS,
        form=Form.LEVEL,
        seasonal=Seasonal.NONE,
        unit="%",
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        monthly = sources[SOURCE].load("FM02")["STRACLUCON"]
        return quarterly_mean(monthly).rename(self.spec.name)
