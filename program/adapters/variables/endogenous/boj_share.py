"""債務残高のうち日銀が保有する割合(Research-Spec.md 6.2節の3.の1.)。

日本銀行の政府債務(PF02)の、所有者・借入先別内訳の「日本銀行」(PFGD220。内国債と国庫短期証券の
合計)を、政府債務合計(PFGD1。債務残高そのもの)で割る。四半期末の月の値どうしで割り、% にする。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarter_end
from application.ports import DataSource, VariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "boj"


class BojShare(VariablePlugin):
    spec = VariableSpec(
        name="boj_share",
        label="債務残高のうち日銀が保有する割合",
        role=Role.ENDOGENOUS,
        form=Form.LEVEL,
        seasonal=Seasonal.QS_TEST,
        unit="%",
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        table = sources[SOURCE].load("PF02")
        held = quarter_end(table["PFGD220"])
        total = quarter_end(table["PFGD1"])
        return (100 * held / total).rename(self.spec.name)
