"""シナリオA・Bで、全処置変数に同じ手順で当てる決まり(Research-Spec.md 5章、5.1節)。

2026年度の残り(両シナリオに共通の値)は変数ごとに作り方が違うため、処置変数のプラグインの
build_future が作る。ここには、その値を受け取ってから先の、全処置変数に共通の手順だけを置く。

- シナリオA：2026年度の水準を、物価と賃金の上昇率の加重平均で年度ごとに伸ばす(延長分)。
- シナリオB：シナリオAの値に、官民投資ロードマップから作る政府の投資(上乗せ分)を足す。

出典から取る値(内閣府の試算の物価・賃金、官民投資額、既存の枠組みの額)は data/ に置いて
fetch で読み、ここでは引数で受け取る。ここに置くのは、研究で決めた区分・割合・手順だけである。
感度分析で替える値(低め・高めの割合、前の年度に厚くする重み、2026年度の補正予算の倍率)は run_config/ に置く。
金額は兆円(名目)のまま返し、処置変数の系列の単位に合わせるのは application の scenario_inputs が行う。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from core.period import fiscal_year, fiscal_years
from core.timeline import COMMON, FORECAST, SCENARIO_START_FISCAL_YEAR

# ---------------------------------------------------------------------------
# シナリオの値の内訳
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioPath:
    """1つの処置変数の、予測期間の値の内訳(5章の最後)。

    合計は持たず、延長分と上乗せ分の和として求める。シナリオAの上乗せ分は0とする。

    Attributes:
        extension: シナリオAの延長分。
        addon: 上乗せ分。
    """

    extension: pd.Series
    addon: pd.Series

    def __post_init__(self) -> None:
        if not self.extension.index.equals(self.addon.index):
            raise ValueError("延長分と上乗せ分の四半期がそろっていない")

    @property
    def total(self) -> pd.Series:
        """合計(延長分＋上乗せ分)。"""
        return self.extension + self.addon


def _fiscal_years_to_fill() -> range:
    """シナリオごとの値を入れる年度(2027〜2031年度)。"""
    return range(SCENARIO_START_FISCAL_YEAR, fiscal_year(FORECAST[-1]) + 1)


def to_quarters(annual: pd.Series) -> pd.Series:
    """年度の額を、その年度の4つの四半期に4分の1ずつ入れる(5章「四半期への入れ方」)。

    予測期間の四半期について返す。2026年度の残りは0とする。

    Args:
        annual: 年度から額への対応。2027〜2031年度をすべて含む。
    """
    missing = set(_fiscal_years_to_fill()) - set(annual.index)
    if missing:
        raise ValueError(f"年度の額が足りない：{sorted(missing)}")
    fy = fiscal_years(FORECAST)
    values = np.where(fy >= SCENARIO_START_FISCAL_YEAR, annual.reindex(fy).to_numpy() / 4, 0.0)
    return pd.Series(values, index=FORECAST)


# ---------------------------------------------------------------------------
# シナリオA(緊縮継続)
# ---------------------------------------------------------------------------

CPI_WEIGHT = 0.6
"""伸び率 g_t の、消費者物価上昇率の重み。"""

WAGE_WEIGHT = 0.4
"""伸び率 g_t の、賃金上昇率の重み。"""


def growth_rates(cpi: pd.Series, wage: pd.Series) -> pd.Series:
    """伸び率 g_t(%)= 0.6 × 消費者物価上昇率 + 0.4 × 賃金上昇率 を年度ごとに求める。

    Args:
        cpi: 年度から消費者物価上昇率(%)への対応。内閣府の試算の値(data/ から読む)。
        wage: 年度から賃金上昇率(%)への対応。cpi と同じ年度を持つ。
    """
    if not cpi.index.equals(wage.index):
        raise ValueError("消費者物価上昇率と賃金上昇率の年度がそろっていない")
    return CPI_WEIGHT * cpi + WAGE_WEIGHT * wage


def extend(common: pd.Series, growth: pd.Series) -> pd.Series:
    """シナリオAの延長分を、予測期間について求める(5章「シナリオA」)。

    年度 t の値は「年度 t-1 の値 × (1 + g_t/100)」とし、その年度の4つの四半期に同じ値を入れる。

    Args:
        common: 2026年度の残り(2026Q3〜2027Q1)の値。処置変数のプラグインの build_future が作る。
            どの処置変数も2026年度の水準のまま横ばいにするため、同じ値が並んでいることを確かめる。
        growth: 年度から伸び率 g_t(%)への対応。2027〜2031年度をすべて含む。
    """
    if not common.index.equals(COMMON):
        raise ValueError(f"2026年度の残り({COMMON[0]}〜{COMMON[-1]})の値を渡す")
    if not np.allclose(common.to_numpy(), common.iloc[0]):
        raise ValueError("2026年度の残りの値が横ばいになっていない")
    years = _fiscal_years_to_fill()
    missing = set(years) - set(growth.index)
    if missing:
        raise ValueError(f"伸び率が足りない年度がある：{sorted(missing)}")
    factors = (1 + growth.loc[list(years)] / 100).cumprod()
    levels = common.iloc[0] * factors
    fy = fiscal_years(FORECAST)
    values = np.where(
        fy >= SCENARIO_START_FISCAL_YEAR, levels.reindex(fy).to_numpy(), common.iloc[0]
    )
    return pd.Series(values, index=FORECAST)


# ---------------------------------------------------------------------------
# シナリオB(積極投資)：区分と入れ先
# ---------------------------------------------------------------------------


class Category(Enum):
    """発展の段階による区分(5章「区分と官の負担割合」)。"""

    PUBLIC = "官需・公共"
    RESEARCH = "研究開発"
    COMMERCIAL_AI = "商業化(AI・半導体とデジタル)"
    COMMERCIAL_OTHER = "商業化(そのほか)"


class Destination(Enum):
    """上乗せ分の入れ先(5章の上乗せ分の作り方の4.)。

    処置変数のプラグインは、自分がどの入れ先にあたるかを宣言する(ports.TreatmentVariablePlugin)。
    """

    INDUSTRY_SPENDING = "産業向け政府支出"
    PUBLIC_INVESTMENT = "公的固定資本形成"
    EXCLUDED = "対象外"  # 造船、コンテンツ、フードテック


CENTER_SHARES: Mapping[Category, float] = {
    Category.PUBLIC: 0.9,
    Category.RESEARCH: 0.5,
    Category.COMMERCIAL_AI: 0.3,
    Category.COMMERCIAL_OTHER: 0.2,
}
"""区分ごとの官の負担割合(本体で用いる中心の値)。低め・高めは run_config/ に置く。"""


@dataclass(frozen=True)
class ItemRule:
    """1つの製品・技術の区分と入れ先。"""

    category: Category
    destination: Destination


ItemKey = tuple[str, str]
"""(分野, 主要な製品・技術等) の組。data/ の官民投資額の行と、ここの一覧を結びつける。"""

_AI = "AI・半導体"
_DIGITAL = "デジタル・サイバーセキュリティ"
_ICT = "情報通信"
_QUANTUM = "量子"
_DEFENSE = "防衛産業"
_AEROSPACE = "航空・宇宙"
_OCEAN = "海洋"
_SHIP = "造船"
_MATERIAL = "マテリアル(重要鉱物・部素材)"
_BIO = "合成生物学・バイオ"
_MEDICAL = "創薬・先端医療"
_GX = "資源・エネルギー安全保障・GX"
_FUSION = "フュージョンエネルギー"
_DISASTER = "防災・国土強靱化"
_PORT = "港湾ロジスティクス"
_FOOD = "フードテック"
_CONTENT = "コンテンツ"

_P, _R, _CA, _CO = (
    Category.PUBLIC,
    Category.RESEARCH,
    Category.COMMERCIAL_AI,
    Category.COMMERCIAL_OTHER,
)
_IND, _INV, _EXC = (
    Destination.INDUSTRY_SPENDING,
    Destination.PUBLIC_INVESTMENT,
    Destination.EXCLUDED,
)

ITEM_RULES: Mapping[ItemKey, ItemRule] = {
    (_AI, "フィジカルAI(特にAIロボット)"): ItemRule(_CA, _IND),
    (_AI, "フィジカル・インテリジェント・システムの中核を担う半導体"): ItemRule(_CA, _IND),
    (_AI, "バーティカルAI(領域特化型AI)"): ItemRule(_CA, _IND),
    (_DIGITAL, "データプラットフォーム"): ItemRule(_CA, _IND),
    (_DIGITAL, "セキュリティの確保された政府・地方公共団体のAX/DX基盤"): ItemRule(_P, _INV),
    (_DIGITAL, "AI時代に対応した先進的セキュリティ製品・サービス"): ItemRule(_CA, _IND),
    (_DIGITAL, "クラウド・データセンター、蓄電池"): ItemRule(_CA, _IND),
    (_DIGITAL, "クラウドネイティブに最適化された医療DX基盤"): ItemRule(_P, _INV),
    (_DIGITAL, "自動運転技術"): ItemRule(_CA, _IND),
    (_ICT, "オール光ネットワーク(APN)"): ItemRule(_CO, _IND),
    (_ICT, "海底ケーブル"): ItemRule(_CO, _IND),
    (_ICT, "次世代ワイヤレス(非地上系ネットワーク、5G/Beyond5G(6G)等)"): ItemRule(_CO, _IND),
    (_QUANTUM, "量子コンピューティング"): ItemRule(_R, _IND),
    (_QUANTUM, "量子通信・ネットワーク"): ItemRule(_R, _IND),
    (_QUANTUM, "量子センシング"): ItemRule(_R, _IND),
    (_DEFENSE, "小型無人航空機"): ItemRule(_P, _INV),
    # 技術開発であるため、区分は官需・公共のまま産業向け政府支出に入れる
    (_DEFENSE, "デュアルユース技術"): ItemRule(_P, _IND),
    (_AEROSPACE, "民間航空機(次期単通路機・次世代航空機)"): ItemRule(_R, _IND),
    (_AEROSPACE, "無人航空機"): ItemRule(_CO, _IND),
    (_AEROSPACE, "空飛ぶクルマ"): ItemRule(_CO, _IND),
    (_AEROSPACE, "ロケット・射場"): ItemRule(_P, _INV),
    (_AEROSPACE, "人工衛星・サービス"): ItemRule(_CO, _IND),
    (_AEROSPACE, "月面探査・低軌道技術"): ItemRule(_R, _IND),
    (_OCEAN, "海洋無人機(海洋ドローン)"): ItemRule(_R, _IND),
    (_OCEAN, "海洋状況把握(MDA)"): ItemRule(_P, _INV),
    (_OCEAN, "革新的海底開発技術"): ItemRule(_R, _IND),
    (_SHIP, "次世代船舶"): ItemRule(_CO, _EXC),
    (_SHIP, "船舶修繕"): ItemRule(_CO, _EXC),
    (_MATERIAL, "永久磁石"): ItemRule(_CO, _IND),
    (_MATERIAL, "グリーン鉄"): ItemRule(_CO, _IND),
    (_MATERIAL, "革新的金属部素材"): ItemRule(_CO, _IND),
    (_MATERIAL, "低炭素金属部素材"): ItemRule(_CO, _IND),
    (_MATERIAL, "一次原料及び二次原料からの製錬・分離精製、解体選別技術"): ItemRule(_CO, _IND),
    (_MATERIAL, "AI等を活用した複合新素材"): ItemRule(_CO, _IND),
    (_BIO, "バイオものづくり"): ItemRule(_CO, _IND),
    (_BIO, "バイオ医薬品・再生医療等製品等"): ItemRule(_CO, _IND),
    (_MEDICAL, "ファーストインクラス製品・ベストインクラス製品"): ItemRule(_CO, _IND),
    (_MEDICAL, "感染症対応製品"): ItemRule(_CO, _IND),
    (_MEDICAL, "革新的デバイス(AI、ロボティクス等)を活用した先端医療"): ItemRule(_CO, _IND),
    (_MEDICAL, "ライフログデータ等を活用したヘルスケア関連サービス"): ItemRule(_CO, _IND),
    (_GX, "次世代型太陽電池(ペロブスカイト太陽電池等)"): ItemRule(_CO, _IND),
    (_GX, "水素等"): ItemRule(_CO, _IND),
    (_GX, "次世代型地熱"): ItemRule(_R, _IND),
    (_GX, "洋上風力"): ItemRule(_CO, _IND),
    (_GX, "次世代革新炉"): ItemRule(_R, _IND),
    (_GX, "GXケミカル"): ItemRule(_CO, _IND),
    (_FUSION, "フュージョンエネルギー"): ItemRule(_R, _IND),
    # 官民投資額には、国土強靱化実施中期計画の分(2030年度までに官民で概ね20兆円強)を含めない。
    # シナリオAの2026年度の水準にすでに含まれているため。
    (_DISASTER, "防災技術"): ItemRule(_P, _INV),
    # 区分は商業化(そのほか)だが、港湾の設備として公的固定資本形成に入れる
    (_PORT, "港湾荷役機械"): ItemRule(_CO, _INV),
    (_PORT, "サイバーポート(港湾物流DX)"): ItemRule(_P, _INV),
    (_PORT, "次世代型倉庫"): ItemRule(_CO, _INV),
    (_FOOD, "植物工場"): ItemRule(_CO, _EXC),
    (_FOOD, "陸上養殖"): ItemRule(_CO, _EXC),
    (_FOOD, "食品機械"): ItemRule(_CO, _EXC),
    (_FOOD, "新規食品"): ItemRule(_CO, _EXC),
    (_CONTENT, "ゲーム"): ItemRule(_CO, _EXC),
    (_CONTENT, "アニメ"): ItemRule(_CO, _EXC),
    (_CONTENT, "マンガ"): ItemRule(_CO, _EXC),
    (_CONTENT, "音楽"): ItemRule(_CO, _EXC),
    (_CONTENT, "実写"): ItemRule(_CO, _EXC),
}
"""製品・技術ごとの区分と入れ先(5.1節)。"""

DUPLICATE_ITEMS: frozenset[ItemKey] = frozenset(
    {
        (_GX, "グリーン鉄"),
        (_MEDICAL, "バイオ医薬品・再生医療等製品等"),
    }
)
"""2つの分野に同じ額が出てくる製品・技術のうち、数えない方の行。もう一方は ITEM_RULES にある。"""

ITEMS_WITHOUT_AMOUNT: frozenset[ItemKey] = frozenset(
    {
        (_DEFENSE, "艦艇"),
        (_SHIP, "LNG運搬船"),
    }
)
"""累計額が示されていないため除く製品・技術。"""


@dataclass(frozen=True)
class RoadmapItem:
    """官民投資額の資料の1行(data/ から読む)。

    Attributes:
        field: 分野。
        name: 主要な製品・技術等。
        amount: 官民投資額の累計(兆円)。示されていない製品・技術は None。
        end_fiscal_year: 期間の終わりの年度(「2040年度までで」なら2040)。amount が None なら None。
    """

    field: str
    name: str
    amount: float | None
    end_fiscal_year: int | None

    @property
    def key(self) -> ItemKey:
        return (self.field, self.name)


def _check_items(items: Iterable[RoadmapItem]) -> list[RoadmapItem]:
    """data/ の行とここの一覧が、過不足なく対応していることを確かめる。"""
    items = list(items)
    keys = [item.key for item in items]
    if len(keys) != len(set(keys)):
        raise ValueError("官民投資額の資料に、同じ(分野, 製品・技術)の行が2つ以上ある")
    expected = set(ITEM_RULES) | DUPLICATE_ITEMS | ITEMS_WITHOUT_AMOUNT
    unknown = set(keys) - expected
    missing = expected - set(keys)
    if unknown or missing:
        raise ValueError(
            f"官民投資額の資料と区分の一覧が対応していない。一覧にない行：{sorted(unknown)}、"
            f"資料にない行：{sorted(missing)}"
        )
    for item in items:
        has_amount = item.amount is not None
        if has_amount != (item.key not in ITEMS_WITHOUT_AMOUNT):
            raise ValueError(f"累計額の有無が一覧と合わない：{item.key}")
        if has_amount and item.end_fiscal_year is None:
            raise ValueError(f"期間の終わりの年度がない：{item.key}")
    return items


# ---------------------------------------------------------------------------
# シナリオB(積極投資)：既存の枠組みの差し引き
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExistingFramework:
    """既存の投資の枠組みの額(data/ から読む)。

    Attributes:
        name: 枠組みの名前。FRAMEWORK_SCOPES の名前と一致させる。
        amount: 枠組み全体の額(兆円)。
        years: 枠組みの年数。年あたりの額は amount / years とする。
    """

    name: str
    amount: float
    years: int

    @property
    def annual(self) -> float:
        return self.amount / self.years


@dataclass(frozen=True)
class FrameworkScope:
    """既存の枠組みの分を差し引く範囲。

    Attributes:
        fields: 差し引く分野。分野のすべての製品・技術を含む。
        items: 分野の外から加える製品・技術。
    """

    fields: frozenset[str]
    items: frozenset[ItemKey] = frozenset()

    def contains(self, key: ItemKey) -> bool:
        return key[0] in self.fields or key in self.items


FRAMEWORK_SCOPES: Mapping[str, FrameworkScope] = {
    "AI・半導体産業基盤強化フレーム": FrameworkScope(frozenset({_AI})),
    "GX経済移行債": FrameworkScope(frozenset({_GX}), frozenset({(_MATERIAL, "グリーン鉄")})),
}
"""既存の枠組みごとの、差し引く範囲(5章の上乗せ分の作り方の5.)。

シナリオAの2026年度の水準にすでに含まれているため、範囲の年度の額から枠組みの年あたりの額を
差し引き、0を下回れば0とする。枠組みの期間の後の年度(AI・半導体の2031年度)も同じ額を差し引く。
"""


# ---------------------------------------------------------------------------
# シナリオB(積極投資)：上乗せ分
# ---------------------------------------------------------------------------


def allocation_weights(
    end_fiscal_year: int, first_weight: float = 1.0, last_weight: float = 1.0
) -> pd.Series:
    """官の投資額を年度に割り振る重み(5章の上乗せ分の作り方の3.、感度分析の3.)。

    2027年度から end_fiscal_year までの年度に、first_weight から last_weight まで直線で変わる
    重みを置く。平均が1になるようにし、累計額は均等割りと同じに保つ。既定の値(どちらも1)は
    均等割りで、前の年度に厚くする場合は run_config/ から 1.5 と 0.5 を渡す。
    """
    if not np.isclose((first_weight + last_weight) / 2, 1.0):
        raise ValueError("重みの平均が1にならない(累計額が変わってしまう)")
    years = range(SCENARIO_START_FISCAL_YEAR, end_fiscal_year + 1)
    if len(years) == 0:
        raise ValueError(f"期間の終わりが{SCENARIO_START_FISCAL_YEAR}年度より前：{end_fiscal_year}")
    weights = np.linspace(first_weight, last_weight, len(years)) if len(years) > 1 else [1.0]
    return pd.Series(weights, index=pd.Index(years, name="fiscal_year"))


def addon(
    items: Iterable[RoadmapItem],
    frameworks: Iterable[ExistingFramework],
    shares: Mapping[Category, float] = CENTER_SHARES,
    first_weight: float = 1.0,
    last_weight: float = 1.0,
) -> dict[Destination, pd.Series]:
    """シナリオBの上乗せ分を、入れ先ごと・年度ごとに求める(5章の上乗せ分の作り方の1.〜5.)。

    Args:
        items: 官民投資額の資料の行(data/ から読む)。
        frameworks: 既存の枠組みの額(data/ から読む)。FRAMEWORK_SCOPES のすべてを含む。
        shares: 区分ごとの官の負担割合。感度分析では run_config/ の低め・高めの値を渡す。
        first_weight, last_weight: 年度に割り振る重み(allocation_weights)。

    Returns:
        産業向け政府支出と公的固定資本形成のそれぞれについて、2027〜2031年度の額(兆円)。
        四半期に入れるには to_quarters を用いる。
    """
    items = _check_items(items)
    frameworks = {fw.name: fw for fw in frameworks}
    if set(frameworks) != set(FRAMEWORK_SCOPES):
        raise ValueError(f"既存の枠組みが一覧と合わない：{sorted(frameworks)}")
    years = pd.Index(_fiscal_years_to_fill(), name="fiscal_year")

    # 1.〜3. 製品・技術ごとに、官の投資額を年度に割り振る
    annual: dict[ItemKey, pd.Series] = {}
    for item in items:
        if item.key in DUPLICATE_ITEMS or item.key in ITEMS_WITHOUT_AMOUNT:
            continue
        rule = ITEM_RULES[item.key]
        if rule.destination is Destination.EXCLUDED:
            continue
        government = item.amount * shares[rule.category]
        weights = allocation_weights(item.end_fiscal_year, first_weight, last_weight)
        annual[item.key] = (government / len(weights) * weights).reindex(years, fill_value=0.0)

    # 4.・5. 入れ先ごとに合計し、既存の枠組みの範囲では差し引く
    totals = {d: pd.Series(0.0, index=years) for d in (_IND, _INV)}
    in_scope: set[ItemKey] = set()
    for name, scope in FRAMEWORK_SCOPES.items():
        keys = [k for k in annual if scope.contains(k)]
        if in_scope & set(keys):
            raise ValueError(f"既存の枠組みの範囲が重なっている：{name}")
        destinations = {ITEM_RULES[k].destination for k in keys}
        if len(destinations) != 1:
            raise ValueError(f"既存の枠組みの範囲に、入れ先の違う製品・技術がある：{name}")
        in_scope |= set(keys)
        group = sum((annual[k] for k in keys), pd.Series(0.0, index=years))
        totals[destinations.pop()] += (group - frameworks[name].annual).clip(lower=0.0)
    for key, values in annual.items():
        if key not in in_scope:
            totals[ITEM_RULES[key].destination] += values
    return totals
