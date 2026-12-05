"""種によるぶれの測り方と、その判断の式(Research-Spec.md 7.4.3節「取り出す組の数の確かめ」
「種によるぶれの測り方」「推定し直した影響の確かめ」)。

どれも仕様書で決めて替えない値と、MCMC を使わない計算であるため、run_config/ ではなくここに置く。
推定を回す手順と、確かめの結果をまとめる手順は application の validate が受け持つ。
候補は、ハイパーパラメータの組(Hyperparams)を想定するが、比べられる値なら何でもよい。
"""

from collections.abc import Hashable, Mapping, Sequence
from typing import TypeVar

Candidate = TypeVar("Candidate", bound=Hashable)

SEEDS = (11, 12, 13, 14)
"""もとの種(run.toml の [mcmc.validate] の seed)に加えて、ぶれを測る種。本番の種(2)と重ならない値とする。"""

ADD_FACTOR = 2.0
"""1位との点数の差が、1回目に測った幅(大きいほう)のこの倍未満の候補を測り足す。

その候補が良いほうにぶれ、1位が悪いほうにぶれれば、差は最大で2つの幅の和まで縮むため。
"""


def width(scores: Sequence[float]) -> float:
    """1つの候補の、種ごとの点数の幅(最大 − 最小)。"""
    if len(scores) < 2:
        raise ValueError(f"幅を求めるには、2つ以上の種の点数が要る：{list(scores)}")
    return float(max(scores) - min(scores))


def best(scores: Mapping[Candidate, float]) -> Candidate:
    """点数が最も小さい候補。"""
    if not scores:
        raise ValueError("候補がない")
    return min(scores, key=lambda c: scores[c])


def top_two(scores: Mapping[Candidate, float]) -> tuple[Candidate, Candidate]:
    """もとの種での1位と2位(1回目に測る候補)。"""
    if len(scores) < 2:
        raise ValueError(f"1位と2位を決めるには、2つ以上の候補が要る：{list(scores)}")
    first, second = sorted(scores, key=lambda c: scores[c])[:2]
    return first, second


def threshold(first_round_widths: Sequence[float]) -> float:
    """測り足す候補を決める、1位との点数の差の上限(1回目に測った2候補の幅のうち大きいほうの2倍)。"""
    if not first_round_widths:
        raise ValueError("1回目に測った幅がない")
    return ADD_FACTOR * float(max(first_round_widths))


def additions(scores: Mapping[Candidate, float], limit: float) -> tuple[Candidate, ...]:
    """測り足す候補。もとの種での1位との点数の差が limit 未満の候補を、1位と2位を除いて点数の順に返す。"""
    ordered = sorted(scores, key=lambda c: scores[c])
    leader = scores[ordered[0]]
    return tuple(c for c in ordered[2:] if scores[c] - leader < limit)


def within_width(difference: float, spread: float) -> bool:
    """「点数の差」の判断。推定し直す前と後の点数の差の大きさが、その候補の幅以下なら真。"""
    return abs(difference) <= spread
