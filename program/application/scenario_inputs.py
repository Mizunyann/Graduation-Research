"""処置変数のシナリオA・Bの値を作る共通の処理(README 3章、Research-Spec.md 5章)。

scenarios(本体の入力)と sensitivity(感度分析の入力)の両方が使い、2つの段階で作り方が食い違わないようにする。

- 2026年度の残り(両シナリオに共通の値)は、処置変数のプラグインの build_future が作る。
- シナリオAの延長分と、シナリオBの上乗せ分の兆円の額は core.scenario が求める。
- ここでは、上乗せ分をプラグインが宣言した入れ先の処置変数に割り当て、四半期の系列にする。
  処置変数の系列はどちらも兆円(四半期の額)であるため、年度の額の4分の1がそのまま系列の単位になる。
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from application.ports import DataSource, TreatmentVariablePlugin
from core import scenario as sc
from core.scenario import CENTER_SHARES, Category, Destination, ExistingFramework, RoadmapItem, ScenarioPath
from core.timeline import COMMON

UNIT_PREFIX = "兆円"
"""処置変数の系列の単位の始まり。上乗せ分(兆円)をそのまま足せることを確かめる。"""


@dataclass(frozen=True)
class TreatmentInputs:
    """処置変数の予測期間の値。

    Attributes:
        paths: 処置変数の名前から、延長分と上乗せ分の内訳への対応(プラグインの順)。
        addon_annual: 上乗せ分の年度ごとの額(兆円)。行は2027〜2031年度、列は処置変数の名前。
    """

    paths: Mapping[str, ScenarioPath]
    addon_annual: pd.DataFrame


def treatment_paths(
    plugins: Sequence[TreatmentVariablePlugin],
    levels: pd.DataFrame,
    sources: Mapping[str, DataSource],
    growth: pd.Series,
    items: Iterable[RoadmapItem],
    frameworks: Iterable[ExistingFramework],
    shares: Mapping[Category, float] = CENTER_SHARES,
    first_weight: float = 1.0,
    last_weight: float = 1.0,
) -> TreatmentInputs:
    """処置変数ごとに、シナリオAの延長分とシナリオBの上乗せ分を作る(5章)。

    Args:
        plugins: 処置変数のプラグイン。入れ先(産業向け政府支出、公的固定資本形成)ごとにちょうど1つ。
        levels: 季節調整をかけた後の、元の水準の過去の系列(data/processed/levels.csv)。
            感度分析で2026年度の水準を替える場合は、替えた系列を渡す。
        sources: 取得先の名前から DataSource への対応。各プラグインの sources をすべて含む。
        growth: 年度から伸び率 g_t(%)への対応(core.scenario.growth_rates)。
        items, frameworks, shares, first_weight, last_weight: core.scenario.addon と同じ。
            本体は中心の割合と均等割り(既定の値)で呼び、感度分析は替えた値で呼ぶ。
    """
    by_destination: dict[Destination, TreatmentVariablePlugin] = {}
    for plugin in plugins:
        name = plugin.spec.name
        if plugin.destination is Destination.EXCLUDED:
            raise ValueError(f"{name}: 入れ先が対象外の処置変数はない")
        if plugin.destination in by_destination:
            other = by_destination[plugin.destination].spec.name
            raise ValueError(f"入れ先「{plugin.destination.value}」の処置変数が2つある：{other}、{name}")
        if not plugin.spec.unit.startswith(UNIT_PREFIX):
            raise ValueError(f"{name}: 単位が兆円でなく、上乗せ分をそのまま足せない：{plugin.spec.unit}")
        by_destination[plugin.destination] = plugin
    needed = {Destination.INDUSTRY_SPENDING, Destination.PUBLIC_INVESTMENT}
    if set(by_destination) != needed:
        missing = sorted(d.value for d in needed - set(by_destination))
        raise ValueError(f"上乗せ分の入れ先に処置変数がない：{missing}")

    annual = sc.addon(items, frameworks, shares, first_weight, last_weight)
    paths: dict[str, ScenarioPath] = {}
    for plugin in plugins:
        name = plugin.spec.name
        history = levels[name]
        common = plugin.build_future(history, {n: sources[n] for n in plugin.sources}, COMMON)
        extension = sc.extend(common, growth).rename(name)
        addon = sc.to_quarters(annual[plugin.destination]).rename(name)
        paths[name] = ScenarioPath(extension=extension, addon=addon)
    addon_annual = pd.DataFrame({p.spec.name: annual[p.destination] for p in plugins})
    return TreatmentInputs(paths=paths, addon_annual=addon_annual)


# ---------------------------------------------------------------------------
# 出典の表から core.scenario の入力を作る
# ---------------------------------------------------------------------------

OUTLOOK_SOURCE, OUTLOOK_KEY = "cao_shisan", "keisuuhyo"
"""内閣府「中長期の経済財政に関する試算」の計数表(現状投影ケース)。"""
CPI_COLUMN, WAGE_COLUMN = "消費者物価上昇率", "賃金上昇率"

ROADMAP_SOURCE, ROADMAP_KEY = "roadmap", "investment"
"""官民投資ロードマップから書き写した官民投資額。"""

FRAMEWORK_SOURCES = (("cao_taisaku", "framework"), ("cas_gx", "framework"))
"""既存の枠組み(AI・半導体産業基盤強化フレーム、GX経済移行債)の額と年数。"""

SOURCE_NAMES = (OUTLOOK_SOURCE, ROADMAP_SOURCE, *(name for name, _ in FRAMEWORK_SOURCES))
"""ここで読む取得先の名前。"""


def outlook_growth(sources: Mapping[str, DataSource]) -> pd.Series:
    """内閣府の試算の消費者物価上昇率と賃金上昇率から、年度ごとの伸び率 g_t(%)を求める(5章のシナリオA)。

    試算のすべての年度について返し、年度の切り出しは core.scenario.extend が行う。索引は年度(int)。
    """
    outlook = sources[OUTLOOK_SOURCE].load(OUTLOOK_KEY)
    outlook.index = [period.year for period in outlook.index]
    return sc.growth_rates(outlook[CPI_COLUMN], outlook[WAGE_COLUMN])


def roadmap_items(sources: Mapping[str, DataSource]) -> list[RoadmapItem]:
    """官民投資額の表の行を RoadmapItem にする。額と年度が空の行(艦艇、LNG運搬船)は None にする。"""
    table = sources[ROADMAP_SOURCE].load(ROADMAP_KEY)
    return [
        RoadmapItem(
            field=row.field,
            name=row.name,
            amount=None if pd.isna(row.amount) else float(row.amount),
            end_fiscal_year=None if pd.isna(row.end_fiscal_year) else int(row.end_fiscal_year),
        )
        for row in table.itertuples(index=False)
    ]


def existing_frameworks(sources: Mapping[str, DataSource]) -> list[ExistingFramework]:
    """既存の枠組みの表(1行ずつ)を ExistingFramework にする。"""
    frameworks = []
    for name, key in FRAMEWORK_SOURCES:
        for row in sources[name].load(key).itertuples(index=False):
            frameworks.append(ExistingFramework(name=row.name, amount=float(row.amount), years=int(row.years)))
    return frameworks
