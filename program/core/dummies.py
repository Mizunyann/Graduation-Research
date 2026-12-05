"""ダミー変数の一覧(Research-Spec.md 6.3節の2.・3.)。

ダミー変数は取得するデータがなく、1とする四半期だけで決まるため、プラグインにせずここに置く。
1とする四半期は、基準とする日から規則で求める(データから選ぶと恣意的になるため)。
0/1 の系列を作る処理は transforms が受け持ち、ここには置かない。
"""

from dataclasses import dataclass
from datetime import date

import pandas as pd

from core.period import QUARTER_FREQ
from core.variable_spec import Form, Role, Seasonal, VariableSpec


@dataclass(frozen=True)
class Dummy:
    """1つのダミー変数。

    Attributes:
        spec: 変数の性質の宣言(外生変数・0/1・季節調整をかけない)。
        day: 基準とする日(出来事が起きた日、消費税率の引き上げの日)。quarter はここから規則で
            求める。論文のダミー変数の一覧の表に、1とする四半期と並べて載せる。
        basis: 基準とする日に何があったか(「リーマン・ブラザーズの破綻」「3%→5%」など)。
            仕様書6.3節の表の括弧の中を書き写したもの。論文の表を本文なしでも読めるようにするため。
        quarter: 1とする四半期。ほかの四半期は0とする。
    """

    spec: VariableSpec
    day: date
    basis: str
    quarter: pd.Period


def _spec(name: str, label: str) -> VariableSpec:
    return VariableSpec(name, label, Role.EXOGENOUS, Form.BINARY, Seasonal.NONE, "なし")


def _event(name: str, label: str, day: date, basis: str) -> Dummy:
    """イベントダミー。出来事が起きた四半期を1とする。

    出来事が四半期の最後の月に起きた場合は、その四半期の中では影響がほとんど表れないため、
    次の四半期を1とする。
    """
    q = pd.Period(day, freq=QUARTER_FREQ)
    if day.month % 3 == 0:
        q += 1
    return Dummy(_spec(name, label), day, basis, q)


_HIKES: tuple[tuple[date, str], ...] = (
    (date(1997, 4, 1), "3%→5%"),
    (date(2014, 4, 1), "5%→8%"),
    (date(2019, 10, 1), "8%→10%、軽減税率の導入"),
)
"""消費税率の引き上げの日と、税率の変わり方。引き上げダミーと駆け込みダミーは、どちらもここから作る。"""


def _hike(day: date, basis: str) -> Dummy:
    """消費税率の引き上げダミー。引き上げの四半期を1とする。"""
    when = f"{day.year}年{day.month}月"
    q = pd.Period(day, freq=QUARTER_FREQ)
    return Dummy(_spec(f"tax_hike_{day.year}", f"消費税率の引き上げ({when})"), day, basis, q)


def _rush(day: date, basis: str) -> Dummy:
    """駆け込みダミー。引き上げの前の四半期を1とする。"""
    when = f"{day.year}年{day.month}月"
    q = pd.Period(day, freq=QUARTER_FREQ) - 1
    label = f"駆け込み需要({when}の引き上げの前)"
    return Dummy(_spec(f"tax_rush_{day.year}", label), day, basis, q)


EVENTS: tuple[Dummy, ...] = (
    _event("event_hanshin", "阪神・淡路大震災", date(1995, 1, 17), "発生"),
    _event("event_lehman", "リーマンショック", date(2008, 9, 15), "リーマン・ブラザーズの破綻"),
    _event("event_tohoku", "東日本大震災", date(2011, 3, 11), "発生"),
    _event("event_covid", "コロナ禍", date(2020, 3, 11), "WHOのパンデミック宣言"),
)
"""イベントダミー(6.3節の2.)。"""

TAX_HIKES: tuple[Dummy, ...] = tuple(_hike(d, b) for d, b in _HIKES)
"""消費税率の引き上げダミー(6.3節の3.)。税収弾性値の推定の年度のダミーも、ここから求める。"""

TAX_RUSHES: tuple[Dummy, ...] = tuple(_rush(d, b) for d, b in _HIKES)
"""駆け込みダミー(6.3節の3.)。"""

DUMMIES: tuple[Dummy, ...] = (*EVENTS, *TAX_HIKES, *TAX_RUSHES)
"""モデルに入れるダミー変数10個。"""
