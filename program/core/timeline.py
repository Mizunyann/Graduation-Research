"""研究で用いる期間と、検証の起点・期先(Research-Spec.md 4章、5章、7.6節)。

どれも仕様書で決めて替えない値であるため、run_config/ ではなくここに置く。
期間どうしの関係(テスト期間は選定期間の次から、など)は、ここにコードで表す。
"""

from dataclasses import dataclass

import pandas as pd

from core.dummies import DUMMIES
from core.hyperparams import DUMMY_LAG
from core.period import fiscal_years, quarters

# ---------------------------------------------------------------------------
# 期間
# ---------------------------------------------------------------------------

FULL_SAMPLE = quarters("1994Q1", "2026Q2")
"""全期間。本番の推定に用いる(4章の6.)。"""

SELECTION = quarters("2012Q4", "2021Q4")
"""選定期間。ハイパーパラメータの候補を比べて選ぶ(4章の1.)。"""

TEST = quarters(SELECTION[-1] + 1, FULL_SAMPLE[-1])
"""テスト期間(2022Q1〜2026Q2)。選んだハイパーパラメータの精度を報告する。"""

FORECAST = quarters(FULL_SAMPLE[-1] + 1, "2032Q1")
"""予測期間(2026Q3〜2032Q1、23期)。"""

SCENARIO_START_FISCAL_YEAR = 2027
"""シナリオA・Bが分かれる最初の年度(5章)。2026年度の予算はすでに決まっているため。"""

COMMON = FORECAST[fiscal_years(FORECAST) < SCENARIO_START_FISCAL_YEAR]
"""予測期間のうち2026年度の残り(2026Q3〜2027Q1)。両シナリオに共通の値を入れる。"""

_FULL_FISCAL_YEARS = sorted(
    fy for fy, n in pd.Series(fiscal_years(FULL_SAMPLE)).value_counts().items() if n == 4
)
"""全期間のうち、4つの四半期がすべてそろう年度(1994〜2025年度)。名目GDPの年度の値はこの年度だけある。"""

TAX_ELASTICITY_YEARS = range(_FULL_FISCAL_YEARS[0] + 2, _FULL_FISCAL_YEARS[-1] + 1)
"""税収弾性値を推定する年度(1996〜2025年度、7.6節)。

式は前の年度の名目GDPの伸び Δlog Y_{t-1} を含み、2年度前の値が要るため、名目GDPの年度の値がある
最初の年度の2年度後から始める。
"""

ELASTICITY_EXCLUDED_YEARS = ((2008, 2009), (2020, 2021), (2008, 2009, 2020, 2021))
"""税収弾性値の確かめで除く年度(7.6節の「推定の後に足した確かめ」の2.)。リーマンショック、コロナ禍、その両方。"""

_HALF = len(TAX_ELASTICITY_YEARS) // 2
ELASTICITY_HALVES = (TAX_ELASTICITY_YEARS[:_HALF], TAX_ELASTICITY_YEARS[_HALF:])
"""税収弾性値の確かめで分ける前半と後半(1996〜2010年度と2011〜2025年度。7.6節の「推定の後に足した確かめ」の5.)。"""

TAX_RATIO_YEAR = 2025
"""T/Y(国の一般会計税収 ÷ 名目GDP)に用いる年度(7.6節)。"""

_FIRST_YEAR, _LAST_YEAR = FULL_SAMPLE[0].year, FULL_SAMPLE[-1].year

DEBT_TERM_PERIODS: dict[str, tuple[int, int]] = {
    f"{_FIRST_YEAR}〜2007年": (_FIRST_YEAR, 2007),
    "2008〜2019年": (2008, 2019),
    "2020〜2021年": (2020, 2021),
    f"2022〜{_LAST_YEAR}年": (2022, _LAST_YEAR),
}
"""債務残高の式の項を平均する時期(暦年の最初と最後。7.6節「VARだけの差が大きくなる理由の確かめ」の2.)。

2008年はリーマン・ショックの年、2020年はコロナ禍の年。2022年は、コロナ禍の後で産業向け政府支出が高い水準に
とどまった時期のうち、精度検証で債務残高の式の産業向け政府支出の係数が変わった年(4章の5.)。
"""

REFIT_EXCLUSIONS: dict[str, tuple[int, int]] = {
    "2022〜2025年": (2022, 2025),
    "2020年以降": (2020, _LAST_YEAR),
    f"{_FIRST_YEAR}〜1997年": (_FIRST_YEAR, 1997),
}
"""産業向け政府支出の係数を求め直すときに外す時期(暦年の最初と最後。7.6節の同じ確かめの3.)。

年ごとの寄与を見て選んだもの。2022〜2025年は寄与が最も大きい時期、2020年以降は産業向け政府支出の水準が
上がった後の時期、1994〜1997年は推定期間の初めで寄与が大きい時期。
"""

# ---------------------------------------------------------------------------
# 検証の起点と期先
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Origin:
    """予測の起点と、評価する期先。"""

    origin: pd.Period
    horizons: range


def evaluation_origins(
    span: pd.PeriodIndex, max_horizon: int | None = None
) -> tuple[Origin, ...]:
    """span の四半期を予測する起点と、評価する期先を規則で求める(4章の2.)。

    - 起点は、span の始まりの1期前から終わりの1期前までの、各年の Q4 とする。
    - 期先は1から、予測する四半期が span を出ない範囲で、最大 max_horizon までとする。
    - 起点より後にダミー変数が1になる四半期があれば、その手前で打ち切る。その係数は
      推定に用いるデータからは推定できず、事前分布のままになるため。
    - 同じ理由で、ダミー変数が1になる四半期の DUMMY_LAG 期後が起点より後にある起点は用いない。
    - 評価できる期先が残らない起点は用いない。
    """
    origins = []
    for origin in quarters(span[0] - 1, span[-1] - 1):
        if origin.quarter != 4:
            continue
        last = span[-1]
        if max_horizon is not None:
            last = min(last, origin + max_horizon)
        usable = True
        for d in DUMMIES:
            if d.quarter > origin:
                last = min(last, d.quarter - 1)
            elif d.quarter + DUMMY_LAG > origin:
                usable = False
        n = (last - origin).n
        if usable and n >= 1:
            origins.append(Origin(origin, range(1, n + 1)))
    return tuple(origins)


SELECTION_ORIGINS = evaluation_origins(SELECTION, max_horizon=8)
"""選定期間の起点(2012Q4・2014Q4〜2018Q4・2020Q4 の7つ)。"""

TEST_ORIGINS = evaluation_origins(TEST)
"""テスト期間の起点(2021Q4〜2025Q4 の5つ)。どれもテスト期間の終わりまで予測する。"""

TEST_HORIZON_GROUPS = (range(1, 5), range(5, 9), range(9, len(TEST) + 1))
"""テスト期間の報告で、期先をまとめる区切り(1〜4期、5〜8期、9〜18期。4章の5.)。"""
