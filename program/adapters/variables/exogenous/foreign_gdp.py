"""輸出ウエイトで加重した海外の実質GDP(外生変数。Research-Spec.md 6.3節の1.の3.)。

1. 国・地域ごとに、季節調整済みの実質GDPの四半期の前期比(自然対数の差×100)を作る。季節調整済みの系列が
   ない国・期間(フィリピン、2010年までの中国)は自分で季節調整をかけ、その結果を記録として返す。
2. 財務省「貿易統計」の国別の輸出額から年ごとの重みを作り、値のある国・地域だけで重みを配り直して
   加重平均する。2026年は2025年の重みを用いる。
3. 加重平均した前期比を積み上げて指数にする(1994Q1＝100)。

未来の値は、国・地域ごとに WEO の実質GDP成長率から四半期の値を作り(adapters/transforms/growth.py)、
2025年の重みで同じように合成する。2026Q2 に実績のない国・地域(ベトナム、フィリピン)は含めない。
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from adapters.transforms.growth import interpolate_annual_growth
from adapters.transforms.seasonal import x13
from application.ports import DataSource, ProjectedVariablePlugin, SeasonalAdjustment
from core.period import quarters
from core.timeline import FULL_SAMPLE
from core.variable_spec import Form, Role, Seasonal, VariableSpec

REGIONS = ("USA", "CHN", "EU", "GBR", "KOR", "TWN", "THA", "SGP", "MYS", "VNM", "IDN", "PHL")
"""対象の国・地域(仕様書6.3節の作り方の1.)。ベトナムは実質GDPの系列がなく、重みにだけ現れる。"""

EU27_CODES = (
    "203", "204", "206", "207", "208", "209", "210", "213", "217", "218", "220", "221", "222", "225",
    "230", "233", "241", "242", "223", "245", "227", "231", "232", "235", "236", "237", "246",
)  # fmt: skip
"""貿易統計の国コードのうち、今の EU 加盟27か国(全期間で同じ範囲にする)。"""

EXPORT_CODES: dict[str, tuple[str, ...]] = {
    "USA": ("304",),
    "CHN": ("105",),
    "EU": EU27_CODES,
    "GBR": ("205",),
    "KOR": ("103",),
    "TWN": ("106",),
    "THA": ("111",),
    "SGP": ("112",),
    "MYS": ("113",),
    "VNM": ("110",),
    "IDN": ("118",),
    "PHL": ("117",),
}
"""国・地域 → 貿易統計の国コード。"""

REGION_LABELS: dict[str, str] = {
    "USA": "米国",
    "CHN": "中国",
    "EU": "EU",
    "GBR": "英国",
    "KOR": "韓国",
    "TWN": "台湾",
    "THA": "タイ",
    "SGP": "シンガポール",
    "MYS": "マレーシア",
    "VNM": "ベトナム",
    "IDN": "インドネシア",
    "PHL": "フィリピン",
}
"""国・地域 → 表に書く名前(外した国・地域の表。describe が書く)。"""

WEO_CODES: dict[str, str] = {region: region for region in REGIONS} | {"EU": "G998"}
"""国・地域 → WEO の国コード(EU は G998)。"""

OECD_LEVELS = ("USA", "GBR", "KOR", "IDN")
EU_EXTENSION = ("DE", "FR", "FI", "SE")
"""EU27 の1995Q1 より前を延ばす4か国(Eurostat の key)。"""

CHINA_SA_FROM = pd.Period("2011Q1", "Q-DEC")
"""中国の季節調整済みの前期比(G1)がある最初の期。それより前は前年同期比から組み立てる。"""

CHINA_BASE_YEAR = 2010
"""前年同期比から指数を組み立てるときに起点にする年(4つの四半期を100とする)。"""

WEIGHT_LAST_YEAR = 2025
"""貿易統計の年の値がある最後の年。それより後の年(2026年)と未来の値には、この年の重みを用いる。"""

BASE_VALUE = 100.0


class ForeignGdp(ProjectedVariablePlugin):
    spec = VariableSpec(
        name="foreign_gdp",
        label="輸出ウエイトで加重した海外の実質GDP",
        role=Role.EXOGENOUS,
        form=Form.LOG100,
        seasonal=Seasonal.COMPONENTS,
        unit="1994Q1=100",
        plot_label="輸出ウエイトで加重した\n海外の実質GDP",  # 規則では「加重した」の後で切れないため
    )
    sources = ("oecd_qna", "eurostat", "dgbas", "singstat", "imf_qnea", "dosm", "customs", "imf_weo")

    def __init__(self, seasonal_adjust: Callable[[pd.Series], SeasonalAdjustment] = x13) -> None:
        self._seasonal_adjust = seasonal_adjust
        self._components: dict[str, SeasonalAdjustment] = {}
        self._excluded = pd.DataFrame()

    @property
    def component_adjustments(self) -> Mapping[str, SeasonalAdjustment]:
        return dict(self._components)

    @property
    def excluded_components(self) -> pd.DataFrame:
        return self._excluded.copy()

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        self._components = {}
        levels = published_levels(sources)
        growth = {region: log_growth(level) for region, level in levels.items()}

        philippines = sources["imf_qnea"].load("PHL")["PHL"]
        philippines = philippines[(philippines.index >= FULL_SAMPLE[0]) & (philippines.index <= FULL_SAMPLE[-1])]
        result = self._seasonal_adjust(philippines.rename("PHL"))
        self._components["PHL"] = result
        growth["PHL"] = log_growth(result.adjusted)

        china_index = china_index_from_yoy(sources["oecd_qna"].load("CHN")["GY"])
        result = self._seasonal_adjust(china_index.rename("CHN"))
        self._components["CHN"] = result
        growth["CHN"] = pd.concat(
            [log_growth(result.adjusted), china_growth_from_2011(sources)]
        ).sort_index()

        weights = export_weights(sources)
        composite = weighted_growth(growth, weights, FULL_SAMPLE[1:])
        self._excluded = excluded_weights(growth, weights, FULL_SAMPLE[1:]).rename(columns=REGION_LABELS)
        index = BASE_VALUE * np.exp(composite.cumsum() / 100)
        start = pd.Series([BASE_VALUE], index=FULL_SAMPLE[:1])
        return pd.concat([start, index]).rename(self.spec.name)

    def build_future(
        self,
        history: pd.Series,
        sources: Mapping[str, DataSource],
        horizon: pd.PeriodIndex,
    ) -> pd.Series:
        last = history.index[-1]
        levels = published_levels(sources)
        levels["CHN"] = BASE_VALUE * np.exp(china_growth_from_2011(sources).cumsum() / 100)
        outlook = sources["imf_weo"].load("gdp")
        growth: dict[str, pd.Series] = {}
        for region, level in levels.items():
            if pd.isna(level.get(last, np.nan)):
                continue  # 2026Q2 に実績がない国・地域は含めない
            rates = outlook[WEO_CODES[region]]
            rates.index = [period.year for period in rates.index]
            path = interpolate_annual_growth(level[level.index <= last].dropna(), rates, horizon)
            growth[region] = log_growth(pd.concat([level[[last]], path]))
        weights = export_weights(sources)
        composite = weighted_growth(growth, weights, horizon)
        return (history.iloc[-1] * np.exp(composite.cumsum() / 100)).rename(self.spec.name)


def published_levels(sources: Mapping[str, DataSource]) -> dict[str, pd.Series]:
    """公表されている季節調整済みの実質GDPの水準(国・地域 → 系列)。単位は国ごとに違ってよい。"""
    levels = {code: sources["oecd_qna"].load(code)["LA"] for code in OECD_LEVELS}
    levels["EU"] = eu_level(sources)
    levels["TWN"] = sources["dgbas"].load("gdp")["GDP"]
    levels["SGP"] = sources["singstat"].load("M015662")["GDP"]
    levels["THA"] = sources["imf_qnea"].load("THA")["THA"]
    levels["MYS"] = sources["dosm"].load("gdp")["GDP"]
    return levels


def eu_level(sources: Mapping[str, DataSource]) -> pd.Series:
    """EU27 の実質GDP。1995Q1 より前は、4か国の合計の伸び率で後ろへ延ばす(仕様書6.3節)。"""
    eu = sources["eurostat"].load("EU27")["EU27_2020"]
    four = sum(sources["eurostat"].load(key)[key] for key in EU_EXTENSION)
    first = eu.index[0]
    earlier = four[four.index < first]
    extended = eu[first] * earlier / four[first]
    return pd.concat([extended, eu]).sort_index()


def china_index_from_yoy(yoy: pd.Series) -> pd.Series:
    """中国の実質の前年同期比(%)から、季節調整をしていない指数を組み立てる(1994Q1〜2010Q4)。

    CHINA_BASE_YEAR の4つの四半期を100とし、「4期前の値 ＝ その期の値 ÷ (1＋前年同期比)」で過去へさかのぼる。
    """
    span = quarters(FULL_SAMPLE[0], f"{CHINA_BASE_YEAR}Q4")
    needed = span[span.year > span[0].year]  # 1995Q1〜: 4期前の値を求めるのに使う前年同期比
    missing = yoy.reindex(needed).isna()
    if missing.any():
        raise ValueError(f"中国の前年同期比に欠けがある：{needed[missing][0]}")
    index = pd.Series(np.nan, index=span)
    index[span.year == CHINA_BASE_YEAR] = BASE_VALUE
    for quarter in reversed(needed):
        index[quarter - 4] = index[quarter] / (1 + yoy[quarter] / 100)
    return index


def china_growth_from_2011(sources: Mapping[str, DataSource]) -> pd.Series:
    """中国の2011Q1 以降の季節調整済みの前期比(%)を、自然対数の差×100 に直す。"""
    g1 = sources["oecd_qna"].load("CHN")["G1"]
    g1 = g1[(g1.index >= CHINA_SA_FROM) & (g1.index <= FULL_SAMPLE[-1])]
    if g1.isna().any() or g1.index[0] != CHINA_SA_FROM:
        raise ValueError("中国の季節調整済みの前期比が2011Q1 から途切れなくそろっていない")
    return 100 * np.log1p(g1 / 100)


def log_growth(level: pd.Series) -> pd.Series:
    """前期比(自然対数の差×100)。値のない期は除く。"""
    return (100 * np.log(level).diff()).dropna()


def export_weights(sources: Mapping[str, DataSource]) -> pd.DataFrame:
    """年ごとの輸出の割合(行は年、列は国・地域。各年の合計が1)。"""
    customs = sources["customs"]
    exports = pd.concat(
        [customs.load(key) for key in sorted(customs.keys) if key.startswith("d42ca")], axis=1
    )
    by_code = {
        col[0]: exports.iloc[:, position]
        for position, col in enumerate(exports.columns)
        if col[0] != "Total"
    }
    totals = {}
    for region, codes in EXPORT_CODES.items():
        missing = [code for code in codes if code not in by_code]
        if missing:
            raise ValueError(f"{region}：貿易統計に国コード {', '.join(missing)} がない")
        totals[region] = sum(by_code[code].fillna(0) for code in codes)
    table = pd.DataFrame(totals)
    table.index = [period.year for period in table.index]
    return table.div(table.sum(axis=1), axis=0)


def _weights_by_period(weights: pd.DataFrame, regions, periods: pd.PeriodIndex) -> pd.DataFrame:
    """期ごとの重み。その四半期が入る年の重みを用い、WEIGHT_LAST_YEAR より後の年はその年の重みを用いる。"""
    years = [min(period.year, WEIGHT_LAST_YEAR) for period in periods]
    missing = sorted(set(years) - set(weights.index))
    if missing:
        raise ValueError(f"{missing[0]}年の輸出の重みがない")
    return weights.loc[years, list(regions)].set_axis(periods)


def excluded_weights(
    growth: Mapping[str, pd.Series], weights: pd.DataFrame, periods: pd.PeriodIndex
) -> pd.DataFrame:
    """値がなく加重平均から外した国・地域と、その重み(対象の国・地域への輸出に占める割合)。

    重みの表にあって前期比のない国・地域(ベトナム)も、全期間で外したものとして含める。
    行は外した国・地域がある期だけ、列は外したことのある国・地域だけとし、外していない欄は欠けた値とする。
    """
    table = pd.DataFrame(
        {region: growth[region].reindex(periods) if region in growth else np.nan for region in weights.columns},
        index=periods,
    )
    out = _weights_by_period(weights, weights.columns, periods).where(table.isna())
    return out.dropna(how="all").dropna(axis=1, how="all")


def weighted_growth(
    growth: Mapping[str, pd.Series], weights: pd.DataFrame, periods: pd.PeriodIndex
) -> pd.Series:
    """国・地域の前期比を、値のある国・地域だけで重みを配り直して加重平均する。

    重みはその四半期が入る年のものを用い、WEIGHT_LAST_YEAR より後の年はその年の重みを用いる。
    """
    table = pd.DataFrame({region: series.reindex(periods) for region, series in growth.items()})
    w = _weights_by_period(weights, table.columns, periods)
    w = w.where(table.notna(), 0.0)
    total = w.sum(axis=1)
    if (total == 0).any():
        raise ValueError(f"値のある国・地域がない期がある：{periods[total == 0][0]}")
    return (table.fillna(0) * w).sum(axis=1) / total
