"""原油価格(JCC、ドル建て。外生変数。Research-Spec.md 6.3節の1.の2.)。

過去の値は、財務省「貿易統計」の月ごとの原油及び粗油(概況品コード30301)の輸入の金額(千円)を数量(kL)で
割り、日本銀行の東京市場のドル円の月中平均で割って、1kL＝6.28981バレルでドル/バレルに直した値を、
四半期の3か月の平均にする。
未来の値は、IMF「世界経済見通し(WEO)」の原油価格の前提(APSP)の年ごとの伸び率と年平均が一致するように、
2026Q2 の実績からなめらかにつないで作る(adapters/transforms/growth.py)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import quarterly_mean
from adapters.transforms.growth import interpolate_annual_growth
from application.ports import DataSource, ProjectedVariablePlugin
from core.variable_spec import Form, Role, Seasonal, VariableSpec

TRADE_SOURCE = "customs"
FX_SOURCE = "boj"
OUTLOOK_SOURCE = "imf_weo"

CRUDE_OIL = "30301"
"""貿易統計の概況品コード(原油及び粗油)。"""

USDJPY_MONTHLY_AVERAGE = "FXERM07"
"""東京市場のドル・円(17時時点の月中平均)。"""

BARRELS_PER_KILOLITER = 6.28981
YEN_PER_THOUSAND_YEN = 1000


class Oil(ProjectedVariablePlugin):
    spec = VariableSpec(
        name="oil",
        label="原油価格(JCC、ドル建て)",
        role=Role.EXOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.NONE,
        unit="ドル/バレル",
    )
    sources = (TRADE_SOURCE, FX_SOURCE, OUTLOOK_SOURCE)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        trade = sources[TRADE_SOURCE].load("d61ma")[CRUDE_OIL]
        yen_per_kl = trade["金額"] * YEN_PER_THOUSAND_YEN / trade["数量"]
        usdjpy = sources[FX_SOURCE].load("FM08")[USDJPY_MONTHLY_AVERAGE]
        dollars_per_barrel = (yen_per_kl / usdjpy / BARRELS_PER_KILOLITER).dropna()
        return quarterly_mean(dollars_per_barrel).rename(self.spec.name)

    def build_future(
        self,
        history: pd.Series,
        sources: Mapping[str, DataSource],
        horizon: pd.PeriodIndex,
    ) -> pd.Series:
        apsp = sources[OUTLOOK_SOURCE].load("apsp")["POILAPSP"]
        apsp.index = [period.year for period in apsp.index]
        growth = (100 * (apsp / apsp.shift(1) - 1)).dropna()
        future = interpolate_annual_growth(history, growth, horizon)
        return future.rename(self.spec.name)
