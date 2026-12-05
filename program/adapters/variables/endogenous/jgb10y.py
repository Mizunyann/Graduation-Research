"""10年物国債の金利(目的変数。Research-Spec.md 6.2節の1.)。

財務省「国債金利情報」の10年の日次の値を、四半期の3か月の平均にする(3章「周期の統一」)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarterly_mean
from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "mof_jgb_rates"


class Jgb10y(VariablePlugin):
    spec = VariableSpec(
        name="jgb10y",
        label="10年物国債の金利",
        role=Role.ENDOGENOUS,
        form=Form.LEVEL,
        seasonal=Seasonal.NONE,
        unit="%",
        is_target=True,
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        daily = sources[SOURCE].load("jgbcm_all")["10年"]
        return quarterly_mean(daily).rename(self.spec.name)
