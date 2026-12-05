"""戦略分野に対応する業種の民間企業設備投資額(中間因子。Research-Spec.md 6.2節の2.)。

財務省「法人企業統計調査」(四半期別、全規模)の業種別の設備投資(当期末新設固定資産、ソフトウェアを
含む)を、17の戦略分野に対応する業種について合算し、段差をつなぐ(6.2節の必要な前処理の1.・2.)。

- 2004年4〜6月期の業種分類の改定は、対象の業種を合算するだけでつながる(情報通信業とその他の運輸業、
  電気機械と情報通信機械がそれぞれ対象に入るため)。
- 2009年4〜6月期の改定は、2009年1〜3月期までの値に、その後の4期の「対象の合計 ÷ (対象の合計＋
  はん用機械)」の平均を掛けてつなぐ。
- ソフトウェアの段差は、2001年4〜6月期までの値に、その後の4期の「ソフトウェアを含む値 ÷ 除く値」の
  平均を掛けてつなぐ。
- 比率は毎回データから計算する(仕様書に書いた値は確認の記録)。季節調整は preprocess がかける。
"""

from collections.abc import Mapping

import pandas as pd

from application.ports import DataSource, VariablePlugin
from core.period import quarters
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SOURCE = "estat_hojin"
KEY = "capex"

INCLUDING_SOFTWARE = "040"
EXCLUDING_SOFTWARE = "225"

TARGET_INDUSTRIES: dict[str, str] = {
    "115": "化学工業",
    "119": "非鉄金属製造業",
    "121": "生産用機械器具製造業",
    "124": "業務用機械器具製造業",
    "122": "電気機械器具製造業",
    "145": "情報通信機械器具製造業",
    "125": "その他の輸送用機械器具製造業",
    "135": "電気業",
    "142": "情報通信業",
    "133": "その他の運輸業",
}
"""17の戦略分野に対応する業種(仕様書6.2節「17の戦略分野と業種の対応」)。"""

GENERAL_PURPOSE = "154"
"""はん用機械器具製造業。対象ではなく、2009年の改定のつなぎにだけ用いる。"""

LATE_INDUSTRIES: dict[str, pd.Period] = {"145": pd.Period("2004Q2", "Q-DEC")}
"""値が途中の期からしかない対象の業種 → 最初の期。それより前は電気機械に含まれるため0として足す。"""

SOFTWARE_LINK = quarters("2001Q3", "2002Q2")
"""ソフトウェアを含む値になった後の4期。比率の平均をとり、それより前の値に掛ける。"""

RECLASSIFICATION_LINK = quarters("2009Q2", "2010Q1")
"""2009年の業種分類の改定の後の4期。比率の平均をとり、それより前の値に掛ける。"""

MILLION_PER_TRILLION = 1_000_000


class StrategicCapex(VariablePlugin):
    spec = VariableSpec(
        name="strategic_capex",
        label="戦略分野に対応する業種の民間企業設備投資額",
        role=Role.ENDOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.X13,
        unit="兆円",
        # report の差の図の題(後ろに「の差(B − A)」が付く)が1行に収まらないため、切る位置を決める。
        # describe の図の題を規則で折り返した位置と同じ
        plot_label="戦略分野に対応する業種の\n民間企業設備投資額",
    )
    sources = (SOURCE,)

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        table = sources[SOURCE].load(KEY)  # 百万円、列は (調査項目, 業種)
        including = target_total(table[INCLUDING_SOFTWARE])
        excluding = target_total(table[EXCLUDING_SOFTWARE])

        general = table[INCLUDING_SOFTWARE][GENERAL_PURPOSE].reindex(RECLASSIFICATION_LINK)
        if general.isna().any():
            raise ValueError(f"{self.spec.name}: はん用機械に、2009年の改定のつなぎに使う期の値がない")
        reclassification = link_ratio(including / (including + general), RECLASSIFICATION_LINK)
        software = link_ratio(including / excluding, SOFTWARE_LINK)

        linked = including.copy()
        linked[linked.index < RECLASSIFICATION_LINK[0]] *= reclassification
        linked[linked.index < SOFTWARE_LINK[0]] *= software
        return (linked / MILLION_PER_TRILLION).rename(self.spec.name)


def target_total(values: pd.DataFrame) -> pd.Series:
    """対象の業種の合計。業種ができる前の期(LATE_INDUSTRIES)だけ0として足し、ほかの欠けはエラーにする。

    Args:
        values: 1つの調査項目の、業種を列とする表。

    Returns:
        どの対象の業種にも値がある最初の期から、最後の期までの合計。
    """
    missing = [code for code in TARGET_INDUSTRIES if code not in values.columns]
    if missing:
        raise ValueError(f"対象の業種の列がない：{', '.join(missing)}")
    target = values[list(TARGET_INDUSTRIES)].copy()
    for code, first in LATE_INDUSTRIES.items():
        before = target.index < first
        if target.loc[before, code].notna().any():
            raise ValueError(f"業種 {code} に {first} より前の値がある")
        target.loc[before, code] = 0.0
    start = target.apply(pd.Series.first_valid_index).max()
    target = target[target.index >= start]
    gaps = target.isna().any(axis=1)
    if gaps.any():
        shown = ", ".join(str(q) for q in target.index[gaps][:5])
        raise ValueError(f"対象の業種に欠けた期がある：{shown}")
    return target.sum(axis=1)


def link_ratio(ratio: pd.Series, period: pd.PeriodIndex) -> float:
    """つなぐ期の比率の平均(4期の平均にするのは、季節の動きを混ぜないため。仕様書6.2節)。"""
    values = ratio.reindex(period)
    if values.isna().any():
        raise ValueError(f"つなぎに使う期({period[0]}〜{period[-1]})に値がない")
    return float(values.mean())
