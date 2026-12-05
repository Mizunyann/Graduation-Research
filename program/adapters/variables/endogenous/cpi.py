"""消費者物価指数(生鮮食品を除く総合。Research-Spec.md 6.2節の3.の3.)。

総務省「消費者物価指数」の2025年基準の長期時系列データ(全国、月次)の原数値を、
四半期の3か月の平均にする。季節調整は、preprocess が全期間に切ってから自分でかける
(総務省の季節調整済指数は2010年1月からしかないため)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarterly_mean
from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "estat_cpi"


class Cpi(VariablePlugin):
    spec = VariableSpec(
        name="cpi",
        label="消費者物価指数(生鮮食品を除く総合)",
        role=Role.ENDOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.X13,
        unit="2025年=100",
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        monthly = sources[SOURCE].load("cpi")["0161"]  # 原数値
        return quarterly_mean(monthly).rename(self.spec.name)
