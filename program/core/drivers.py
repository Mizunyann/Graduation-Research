"""VARだけで求めた債務残高の差が大きくなる理由の確かめの式(Research-Spec.md 7.6節
「VARだけの差が大きくなる理由の確かめ」)。

期間は timeline に置き、ここには式だけを置く。値は、兆円に直す to_yen を除き、どれもモデルに入れる形
(自然対数の100倍か水準を、推定期間の平均で中心化したもの)で受け取る。要因の名前は application の ports が
決めるため、ここでは扱う要因を引数の文字列で受け取る。
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def years(index: pd.PeriodIndex, first: int, last: int) -> np.ndarray:
    """四半期の並びのうち、暦年が first〜last(両端を含む)に入る期を真とする配列。"""
    year = np.asarray(index.year)
    return (year >= first) & (year <= last)


# ---------------------------------------------------------------------------
# 1. 差の要因別の内訳
# ---------------------------------------------------------------------------


def to_yen(contributions: pd.Series, level_diff: float) -> pd.Series:
    """要因ごとの寄与(自然対数の100倍。終点まで足し上げたもの)を、水準の差(兆円)に寄与の割合で分ける。

    寄与 ÷ 寄与の合計 × 水準の差。合計すると水準の差に一致する。

    Raises:
        ValueError: 寄与の合計が0の場合(割合が決まらない)。
    """
    total = float(contributions.sum())
    if total == 0.0:
        raise ValueError("寄与の合計が0のため、兆円に分けられない")
    return contributions / total * level_diff


def per_yen(yen: Mapping[str, float], addon_totals: Mapping[str, float]) -> pd.Series:
    """処置変数ごとに、上乗せ分1円あたりの債務残高の増え方(兆円に直した寄与 ÷ 上乗せ分の累計)。

    Args:
        yen: 処置変数の名前から、その処置変数の項の寄与(兆円)への対応。
        addon_totals: 処置変数の名前から、シナリオBでの上乗せ分の累計(兆円)への対応。

    Raises:
        ValueError: 上乗せ分の累計がない、または0以下の処置変数がある場合。
    """
    out = {}
    for name, value in yen.items():
        total = addon_totals.get(name)
        if total is None or total <= 0.0:
            raise ValueError(f"{name} の上乗せ分の累計が正でないため、1円あたりの値が決まらない")
        out[name] = value / total
    return pd.Series(out, dtype=float)


# ---------------------------------------------------------------------------
# 2. 債務残高の式の項の時期別の平均
# ---------------------------------------------------------------------------


def period_means(terms: pd.DataFrame, periods: Mapping[str, tuple[int, int]]) -> pd.DataFrame:
    """各期の要因ごとの項(と実際の変化)を、時期ごとに平均する。

    Args:
        terms: 行が四半期(PeriodIndex)、列が要因などの表。
        periods: 時期の名前から、暦年の最初と最後への対応。

    Returns:
        行が terms の列、列が時期の表。

    Raises:
        ValueError: どの期も入らない時期がある場合。
    """
    out = {}
    for name, (first, last) in periods.items():
        mask = years(terms.index, first, last)
        if not mask.any():
            raise ValueError(f"時期 {name} に入る期がない")
        out[name] = terms[mask].mean()
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 3. 係数の時期ごとの寄与
# ---------------------------------------------------------------------------


def remainder(change: pd.Series, terms: pd.DataFrame, target: str) -> pd.Series:
    """実際の値から、target 以外の項の和を引いた残り。

    terms は変化の形(自分のラグの項は「項 − 1期前の値」)のため、「実際の変化 − target 以外の項の和」と同じ。
    """
    if target not in terms.columns:
        raise ValueError(f"項 {target} がない")
    return change - terms.drop(columns=target).sum(axis=1)


def refit(x: pd.Series, rest: pd.Series, excluded: tuple[int, int] | None = None) -> float:
    """定数項を置かない最小二乗法で求め直した係数 Σ(x × 残り) ÷ Σx²。

    Args:
        x: 各期の説明変数の値(中心化したもの)。
        rest: 各期の残り(remainder)。
        excluded: 外す時期の暦年の最初と最後。None なら外さない。
    """
    keep = np.ones(len(x), dtype=bool)
    if excluded is not None:
        keep = ~years(x.index, *excluded)
    xs, rs = x.to_numpy()[keep], rest.to_numpy()[keep]
    denominator = float(xs @ xs)
    if denominator == 0.0:
        raise ValueError("説明変数がすべて0のため、係数を求め直せない")
    return float(xs @ rs) / denominator


def yearly_contributions(x: pd.Series, rest: pd.Series) -> pd.DataFrame:
    """暦年ごとの、説明変数の平均・寄与 Σ(x × 残り)・全期間の合計を100%とした割合。

    寄与の全期間の合計を Σx² で割ると、refit(何も外さない場合)の係数になる。

    Returns:
        行が暦年、列が mean(x の平均)、contribution(寄与)、share(割合。%)の表。
    """
    product = x * rest
    total = float(product.sum())
    if total == 0.0:
        raise ValueError("寄与の合計が0のため、割合が決まらない")
    year = pd.Index(np.asarray(x.index.year), name="year")
    out = pd.DataFrame({"mean": x.groupby(year).mean(), "contribution": product.groupby(year).sum()})
    out["share"] = 100.0 * out["contribution"] / total
    return out


def benchmark(posterior_mean: float, per_yen_value: float) -> float:
    """会計上の関係(上乗せ分1円あたり1円)に当たる係数の目安(事後平均 ÷ 1円あたりの値)。"""
    if per_yen_value == 0.0:
        raise ValueError("1円あたりの値が0のため、目安が決まらない")
    return posterior_mean / per_yen_value
