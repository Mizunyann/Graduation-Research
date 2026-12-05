"""名目実効為替レート(Research-Spec.md 6.2節の3.)。

日本銀行の名目実効為替レート指数(FM09 の FX180110001、2020年＝100)の月次の値を、
四半期の3か月の平均にする(3章「周期の統一」)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarterly_mean
from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "boj"


class Neer(VariablePlugin):
    spec = VariableSpec(
        name="neer",
        label="名目実効為替レート",
        role=Role.ENDOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.NONE,
        unit="2020年=100",
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        monthly = sources[SOURCE].load("FM09")["FX180110001"]
        return quarterly_mean(monthly).rename(self.spec.name)
