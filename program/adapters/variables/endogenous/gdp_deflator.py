"""GDPデフレーター(Research-Spec.md 6.2節の3.)。

内閣府「四半期別GDP速報」の四半期デフレーター季節調整系列(2020暦年＝100)の国内総生産(支出側)。
指数であり年率換算はないため、そのまま用いる(3章「周期の統一」)。
"""

from collections.abc import Mapping

import pandas as pd

from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "esri_qe"


class GdpDeflator(VariablePlugin):
    spec = VariableSpec(
        name="gdp_deflator",
        label="GDPデフレーター",
        role=Role.ENDOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.PUBLISHED,
        unit="2020暦年=100",
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        return sources[SOURCE].load("def-qk")["GDP"].rename(self.spec.name)
