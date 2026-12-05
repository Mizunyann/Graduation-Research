"""実質GDP(目的変数。Research-Spec.md 6.2節の1.)。

内閣府「四半期別GDP速報」の実質季節調整系列(2020暦年連鎖価格)の国内総生産(支出側)。
年率換算の金額を4で割って四半期の金額にし、10億円を兆円に直す(3章「周期の統一」)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import annualized_to_quarterly
from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "esri_qe"


class RealGdp(VariablePlugin):
    spec = VariableSpec(
        name="real_gdp",
        label="実質GDP",
        role=Role.ENDOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.PUBLISHED,
        unit="兆円(2020暦年連鎖価格)",
        is_target=True,
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        annualized = sources[SOURCE].load("gaku-jk")["GDP"]  # 10億円、年率
        return (annualized_to_quarterly(annualized) / 1000).rename(self.spec.name)
