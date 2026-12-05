"""公的固定資本形成(研究開発を除く。処置変数。Research-Spec.md 6.4節の2.)。

内閣府「四半期別GDP速報」の名目季節調整系列の公的固定資本形成を、年率換算の金額を4で割って四半期の金額にし、
10億円を兆円に直す(3章「周期の統一」)。そこから、公的部門(公的非金融企業、公的金融機関、一般政府)の
研究開発の分を差し引く。

- 1994〜2024年：国民経済計算の年次推計の付表22「固定資本マトリックス(名目)」の研究・開発の暦年の値の
  4分の1を、その年の4つの四半期から差し引く。
- 2025年以降：付表22の最後の年(2024年)の、公的部門の総固定資本形成の合計に占める研究開発の割合を、
  その四半期の公的固定資本形成に掛けた値を差し引く。

研究開発の分には季節による動きがないため、差し引いた後も公表されている季節調整済みの系列として扱う。
未来の値(2026年度の残り)は、2026Q2 の値のまま横ばいにする(5章)。
"""

from collections.abc import Mapping

import pandas as pd

from adapters.transforms.frequency import annualized_to_quarterly, spread_calendar_year
from application.ports import DataSource, TreatmentVariablePlugin
from core.scenario import Destination
from core.variable_spec import Form, Role, Seasonal, VariableSpec

QE_SOURCE = "esri_qe"
ANNUAL_SOURCE = "esri_annual"

RESEARCH = "研究・開発"
TOTAL = "総固定資本形成合計"
TRILLION_PER_BILLION = 1e-3


class PublicInvestment(TreatmentVariablePlugin):
    spec = VariableSpec(
        name="public_investment",
        label="公的固定資本形成(研究開発を除く)",
        role=Role.TREATMENT,
        form=Form.LOG100,
        seasonal=Seasonal.PUBLISHED,
        unit="兆円(名目)",
    )
    sources = (QE_SOURCE, ANNUAL_SOURCE)
    destination = Destination.PUBLIC_INVESTMENT

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        annualized = sources[QE_SOURCE].load("gaku-mk")["PublicInvestment"]  # 10億円、年率
        investment = annualized_to_quarterly(annualized) * TRILLION_PER_BILLION
        matrix = sources[ANNUAL_SOURCE].load("fixed_capital_matrix")
        research = public_research(matrix, investment)
        return (investment - research).rename(self.spec.name)

    def build_future(
        self,
        history: pd.Series,
        sources: Mapping[str, DataSource],
        horizon: pd.PeriodIndex,
    ) -> pd.Series:
        return pd.Series(history.iloc[-1], index=horizon, name=self.spec.name)


def public_research(matrix: pd.DataFrame, investment: pd.Series) -> pd.Series:
    """公的固定資本形成(四半期、兆円)の四半期ごとに差し引く研究開発の分(兆円)。

    Args:
        matrix: 付表22。行は暦年の PeriodIndex、列は (資産, 部門) の MultiIndex、値は10億円。
        investment: 四半期の公的固定資本形成(兆円)。
    """
    research = matrix[RESEARCH].sum(axis=1) * TRILLION_PER_BILLION
    total = matrix[TOTAL].sum(axis=1) * TRILLION_PER_BILLION
    research.index = [period.year for period in research.index]
    last = research.index[-1]
    share = research[last] / total.iloc[-1]

    by_year = spread_calendar_year(research)
    covered = investment.index[investment.index.year <= last]
    missing = covered.difference(by_year.index)
    if len(missing):
        raise ValueError(f"研究開発の年次の値がない四半期がある：{', '.join(map(str, missing[:5]))}")
    recent = investment[investment.index.year > last] * share
    return pd.concat([by_year.reindex(covered), recent])
