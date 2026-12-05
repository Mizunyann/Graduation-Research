"""米国10年国債の利回り(外生変数。Research-Spec.md 6.3節の1.の1.)。

過去の値は、米連邦準備制度理事会(FRB)「H.15」の10年の日次の値を、四半期の3か月の平均にする。
未来の値は、米議会予算局(CBO)の四半期の見通しを、2026Q2 の値が実績と一致するように上下に平行移動する
(各四半期の値 ＝ 2026Q2の実績 ＋(その四半期の見通し − 2026Q2の見通し))。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarterly_mean
from application.ports import DataSource, ProjectedVariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

HISTORY_SOURCE = "frb_h15"
OUTLOOK_SOURCE = "cbo"
OUTLOOK_COLUMN = "10-Year Treasury note"


class Ust10y(ProjectedVariablePlugin):
    spec = VariableSpec(
        name="ust10y",
        label="米国10年国債の利回り",
        role=Role.EXOGENOUS,
        form=Form.LEVEL,
        seasonal=Seasonal.NONE,
        unit="%",
    )
    sources = (HISTORY_SOURCE, OUTLOOK_SOURCE)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        daily = sources[HISTORY_SOURCE].load("ust10y")["RIFLGFCY10_N.B"]
        return quarterly_mean(daily).rename(self.spec.name)

    def build_future(
        self,
        history: pd.Series,
        sources: Mapping[str, DataSource],
        horizon: pd.PeriodIndex,
    ) -> pd.Series:
        last_quarter = history.index[-1]
        if len(horizon) == 0 or horizon[0] != last_quarter + 1:
            raise ValueError(f"{self.spec.name}: horizon が最後の実績の次の四半期から始まっていない")
        outlook = sources[OUTLOOK_SOURCE].load("projections")[OUTLOOK_COLUMN]
        needed = outlook.reindex(horizon.insert(0, last_quarter))
        if needed.isna().any():
            raise ValueError(f"{self.spec.name}: CBO の見通しに、平行移動に使う四半期の値がない")
        shift = history.iloc[-1] - needed[last_quarter]
        return (needed[horizon] + shift).rename(self.spec.name)
