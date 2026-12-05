"""考察の事後計算と、シナリオBの予算の制約の式(Research-Spec.md 6.5節、7.6節)。

ここには1期分の式だけを置く。期をまたいで持ち越す値(前の期の平均利率、Δ^会計 など)は
application の projection が持ち、1期ごとにここの関数を呼ぶ。どの関数も、パラメータの組の数だけ
並んだ numpy の配列をまとめて計算できる。

単位(6.5.1)：
- 金額は、どれも同じ単位の円建ての四半期の金額で渡す(債務残高は四半期末の残高)。
- 「%」と書いた引数は%のまま渡し、関数の中で100で割る。モデルが%で予測するため。
- φ、k、T/Y は比(%ではない)とする。
出典から取る値(2026Q2時点の平均利率・当座預金など、2025年度の税収)は data/ に置いて fetch で読み、ここでは引数で受け取る。
税収弾性値 e0, e1 の推定は statsmodels を使うため、ここには置かない
(application の scenarios と adapters の models/tax_elasticity)。
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.dummies import TAX_HIKES
from core.period import fiscal_year, fiscal_years

Array = np.ndarray | float

# ---------------------------------------------------------------------------
# 単位と債務残高対GDP比(6.5.1、6.5.2)
# ---------------------------------------------------------------------------


def nominal_gdp(real: Array, deflator: Array) -> Array:
    """名目GDP = 実質GDP × GDPデフレーター ÷ 100(デフレーターは基準年を100とする指数)。"""
    return real * deflator / 100


def debt_to_gdp(debt: np.ndarray, nominal: np.ndarray) -> np.ndarray:
    """債務残高対GDP比(%)= t 期末の債務残高 ÷ t-3〜t 期の名目GDPの合計 × 100。

    Args:
        debt: 債務残高。最後の軸を期とする。
        nominal: 名目GDP。debt と同じ形。予測の最初の3期の比を求めるには、その前の3期の
            実績をつなげて渡す。

    Returns:
        debt と同じ形。直近4四半期がそろわない最初の3期は NaN とする。
    """
    if debt.shape != nominal.shape:
        raise ValueError("債務残高と名目GDPの形がそろっていない")
    annual = nominal[..., 3:] + nominal[..., 2:-1] + nominal[..., 1:-2] + nominal[..., :-3]
    ratio = np.full(debt.shape, np.nan)
    ratio[..., 3:] = debt[..., 3:] / annual * 100
    return ratio


# ---------------------------------------------------------------------------
# ネットの利払い費(6.5.3)
# ---------------------------------------------------------------------------


BOJ_SHARE_MAX = 100.0
"""日銀保有割合(%)の上限。定義から(7.4.4節「日銀保有割合の下限と上限」)。"""


def holdings_floor_ratio(holdings: pd.Series, banknotes: pd.Series) -> float:
    """下限の比 m = 四半期末の「日銀の国債の保有額 ÷ 日銀券の残高」の最小値(7.4.4節「下限」)。

    Args:
        holdings: 日銀の国債の保有額(政府債務の「日本銀行」の額)。月次の PeriodIndex。
        banknotes: 日本銀行勘定の発行銀行券。月次の PeriodIndex。
            どちらも同じ単位で、求める期間(最初の四半期末〜起点の月)に切って渡す。

    Raises:
        ValueError: 四半期末の月で、2つがそろう月が1つもない場合。
    """
    ratio = (holdings / banknotes).dropna()
    ratio = ratio[ratio.index.month % 3 == 0]
    if ratio.empty:
        raise ValueError("日銀の国債の保有額と日銀券の残高がそろう四半期末の月がない")
    return float(ratio.min())


def boj_share_floor(debt: Array, holdings_floor: float) -> Array:
    """日銀保有割合の下限(%)= 100 × m × N ÷ D_t(7.4.4節「下限」)。

    Args:
        debt: その計算に用いる債務残高 D_t。シナリオBは予算の制約で置き換えた D^B_t。
        holdings_floor: m × N。日銀が少なくとも持つ国債の額(debt と同じ単位)。
    """
    return 100 * holdings_floor / debt


def clip_boj_share(share: Array, debt: Array, holdings_floor: float) -> Array:
    """日銀保有割合を、下限(boj_share_floor)〜100%の範囲に収める(7.4.4節「日銀保有割合の下限と上限」)。

    VARの中で毎期の予測値を収めるときと、利払い費とネットの負債の計算(net_interest・net_liabilities)に
    入れる直前に用いる。下限の D_t には、その計算に用いる債務残高を渡す。
    """
    return np.clip(share, boj_share_floor(debt, holdings_floor), BOJ_SHARE_MAX)


@dataclass(frozen=True)
class InterestBase:
    """ネットの利払い費の計算で、2026Q2時点の値に固定するもの(6.5.3「用いるデータ」)。

    Attributes:
        average_rate: 平均利率 r̄ の出発点 r̄_{2026Q2}(%)。公表は年度末だけのため、2026年3月末の
            実績から update_average_rate で2026Q2の1期だけ進めて作る。
        refinancing_share: φ。1年間に借り換える割合(比)。refinancing_share で求める。
        current_account_ratio: k。当座預金 ÷ (日銀保有割合 × D)(比)。current_account_ratio で求める。
        bills: 日銀以外が持つ国庫短期証券 S(2026Q2の残高で固定)。2026Q2の日銀の保有は0のため、
            予測期間も日銀は国庫短期証券を持たないとみなす。
        fiscal_loans: 財政投融資の貸付金 L(2026Q2の残高で固定)。
        fx_reserves: 外貨準備の円建ての額(2026Q2)。外貨建ての額をこの時点で固定する。
        exchange_rate: 名目実効為替レート(2026Q2)。値が大きいほど円高。
        fx_yield: 外貨準備の利回り r^FX(%)。2026Q2時点で分かる最新の実績(2025年度)で固定する。
            fx_yield で求める。
        holdings_floor: 日銀保有割合の下限に用いる m × N(7.4.4節「下限」)。m は holdings_floor_ratio、
            N は2026Q2末の日銀券の残高。日銀が少なくとも持つ国債の額を表す。
    """

    average_rate: float
    refinancing_share: float
    current_account_ratio: float
    bills: float
    fiscal_loans: float
    fx_reserves: float
    exchange_rate: float
    fx_yield: float
    holdings_floor: float


def refinancing_share(
    refinancing: float,
    discount_issued: float,
    outstanding: float,
    discount_outstanding: float,
) -> float:
    """φ = (借換債の発行額 − その年度の割引短期国債の発行額)
         ÷ (前年度末の普通国債の残高 − 前年度末の割引短期国債の残高)。

    割引短期国債(1年物)は借換債として発行され、毎年すべてが借り換わる。平均利率 r̄ は割引国債を
    除いた利付きの普通国債の平均であり、割引短期国債は国庫短期証券 S として政策金利で計算するため、
    分子と分母の両方から除いて範囲をそろえる(6.5.3)。

    Args:
        refinancing: 国債発行計画の借換債の発行額。
        discount_issued: その年度の割引短期国債の発行額。
        outstanding: 前年度末の普通国債の残高。
        discount_outstanding: 前年度末の割引短期国債の残高。
    """
    return (refinancing - discount_issued) / (outstanding - discount_outstanding)


def current_account_ratio(current_account: float, boj_share: float, debt: float) -> float:
    """k = 2026Q2の日銀当座預金 ÷ (日銀保有割合 × 債務残高)。

    日銀保有割合の分母は債務残高そのものであるため、分母の「日銀保有割合 × D」は日銀が持つ
    国債の額(政府債務の「日本銀行」の額)と一致する。①と同じ測り方にそろえるため、日本銀行勘定の
    国債は用いない(6.2節、6.5.3)。

    Args:
        current_account: 2026Q2の日銀当座預金。
        boj_share: 2026Q2の日銀保有割合(%)。
        debt: 2026Q2末の債務残高。
    """
    return current_account / (boj_share / 100 * debt)


def fx_yield(income: float, reserves: float) -> float:
    """r^FX(%)= 外国為替資金特別会計の運用収入 ÷ 外貨準備 × 100。"""
    return income / reserves * 100


def update_average_rate(
    rate_prev: Array,
    debt_prev: Array,
    debt: Array,
    yield_10y: Array,
    phi: float,
    bills_prev: Array,
    bills: Array,
) -> Array:
    """平均利率を1期分更新する(%)。

    B_t = D_t − S^全_t(国庫短期証券を除いた債務。S^全_t は日銀が持つ分を含めた国庫短期証券)として、
    r̄_t = r̄_{t-1} + N_t / B_t × (i_t − r̄_{t-1})、N_t = φ/4 × B_{t-1} + max(B_t − B_{t-1}, 0)。
    満期が来て借り換える分と新たに増えた分だけが、その期の10年物国債の金利 i_t で発行される。
    r̄ は B の平均利率とみなすため、残高も B にそろえる。財務省の平均利率は持ち手に関係なく割引国債を
    除いて計算されており、D_t も日銀が持つ分を含むため、除く国庫短期証券も日銀が持つ分を含める(6.5.3)。

    Args:
        rate_prev: 前の期の平均利率 r̄_{t-1}(%)。
        debt_prev, debt: 前の期末と t 期末の債務残高。
        yield_10y: t 期の10年物国債の金利 i_t(%)。
        phi: φ(比)。
        bills_prev, bills: 前の期末と t 期末の国庫短期証券の全体 S^全(日銀が持つ分を含む)。
            予測期間では日銀は国庫短期証券を持たないとみなすため S^全 = S となり、InterestBase.bills を
            両方に渡す。出発点と再現の確かめでは各期末の実績を渡す。
    """
    base_prev = debt_prev - bills_prev
    base = debt - bills
    issued = phi / 4 * base_prev + np.maximum(base - base_prev, 0)
    return rate_prev + issued / base * (yield_10y - rate_prev)


@dataclass(frozen=True)
class InterestCost:
    """t 期のネットの利払い費の内訳(四半期の金額)。

    Attributes:
        bonds: ①a 日銀以外が持つ債務のうち、国庫短期証券を除いた分の利息(平均利率 r̄)。
        bills: ①b 日銀以外が持つ国庫短期証券の利息(政策金利)。
        reserves: ② 日銀当座預金への付利。
        assets: ③ 政府の金融資産(財投の貸付金と外貨準備)から得る利息。
    """

    bonds: Array
    bills: Array
    reserves: Array
    assets: Array

    @property
    def total(self) -> Array:
        """ネットの利払い費 = ①a + ①b + ② − ③。"""
        return self.bonds + self.bills + self.reserves - self.assets


def net_interest(
    debt_prev: Array,
    boj_share_prev: Array,
    rate_prev: Array,
    policy_rate: Array,
    exchange_rate_prev: Array,
    base: InterestBase,
) -> InterestCost:
    """t 期のネットの利払い費を求める(6.5.3)。

    利息は期首(前の期末)の残高に掛かるため、残高・日銀保有割合・平均利率・為替は t-1 期の値を
    用いる。国庫短期証券の利息(①b)と当座預金への付利(②)は、期中の政策金利で決まるため t 期の
    政策金利を用いる。
    利率は年率であるため、4で割って四半期の金額にする。

    Args:
        debt_prev: 前の期末の債務残高 D_{t-1}。
        boj_share_prev: 前の期末の日銀保有割合(%)。
        rate_prev: 前の期の平均利率 r̄_{t-1}(%)。
        policy_rate: t 期の政策金利(%)。
        exchange_rate_prev: 前の期末の名目実効為替レート。外貨準備の円建ての額の換算に用いる。
        base: 2026Q2時点で固定する値。
    """
    share = boj_share_prev / 100
    rate = rate_prev / 100
    bonds = ((1 - share) * debt_prev - base.bills) * rate
    bills = base.bills * policy_rate / 100
    reserves = _current_account(debt_prev, boj_share_prev, base) * policy_rate / 100
    fx_reserves = _fx_reserves(exchange_rate_prev, base)
    assets = base.fiscal_loans * rate + fx_reserves * base.fx_yield / 100
    return InterestCost(bonds / 4, bills / 4, reserves / 4, assets / 4)


def _current_account(debt: Array, boj_share: Array, base: InterestBase) -> Array:
    """日銀当座預金 K = k × 日銀保有割合 × D(6.5.3 の②)。"""
    return base.current_account_ratio * boj_share / 100 * debt


def _fx_reserves(exchange_rate: Array, base: InterestBase) -> Array:
    """外貨準備の円建ての額 F。外貨建ての額を固定し、名目実効為替レートで換算する(6.5.3 の③)。"""
    return base.fx_reserves * base.exchange_rate / exchange_rate


def net_liabilities(
    debt: Array, boj_share: Array, exchange_rate: Array, base: InterestBase
) -> Array:
    """統合政府のネットの負債 = (1 − 日銀保有割合) D + K − L − F(6.5.4)。

    ネットの利払い費(①a + ①b + ② − ③)が利息を生む元の残高にあたる。金利と成長率の差の r の
    分母に、期首(前の期末)の値を用いる。

    Args:
        debt: 期末の債務残高 D。
        boj_share: 期末の日銀保有割合(%)。
        exchange_rate: 期末の名目実効為替レート。
        base: 2026Q2時点で固定する値。
    """
    return (
        (1 - boj_share / 100) * debt
        + _current_account(debt, boj_share, base)
        - base.fiscal_loans
        - _fx_reserves(exchange_rate, base)
    )


# ---------------------------------------------------------------------------
# 年度ごとの示し方(6.5.3「示し方」)
# ---------------------------------------------------------------------------


def fiscal_year_totals(
    values: np.ndarray, periods: pd.PeriodIndex
) -> tuple[pd.Index, np.ndarray]:
    """四半期の値を、年度ごとに合計する。4つの四半期がそろう年度だけを返す。

    Args:
        values: 最後の軸を期とする配列。
        periods: values の最後の軸の四半期。

    Returns:
        (年度の並び, 合計の配列)。合計の配列は、最後の軸が年度になる。
    """
    if values.shape[-1] != len(periods):
        raise ValueError("値の期の数と四半期の数が合わない")
    fy = fiscal_years(periods)
    years = [y for y in sorted(set(fy)) if (fy == y).sum() == 4]
    totals = np.stack([values[..., np.asarray(fy == y)].sum(axis=-1) for y in years], axis=-1)
    return pd.Index(years, name="fiscal_year"), totals


def ratio_to_gdp(amount: Array, nominal: Array) -> Array:
    """名目GDP比(%)。年度の利払い費と、年度の4つの四半期の名目GDPの合計に用いる。"""
    return amount / nominal * 100


# ---------------------------------------------------------------------------
# 金利と成長率の差(6.5.4)
# ---------------------------------------------------------------------------


def effective_rate(
    interest: np.ndarray, liabilities_prev: np.ndarray, periods: pd.PeriodIndex
) -> tuple[pd.Index, np.ndarray]:
    """年度ごとの統合政府の実効の金利 r(%)。

    r = 年度の4期のネットの利払い費の合計 ÷ 年度の4期の期首のネットの負債の平均 × 100。
    四半期ごとの実効の金利を、ネットの負債で重みづけて平均したものにあたる。

    Args:
        interest: 四半期ごとのネットの利払い費(InterestCost.total)。最後の軸を期とする。
        liabilities_prev: 同じ期の、期首(前の期末)のネットの負債(net_liabilities)。
        periods: 最後の軸の四半期。

    Returns:
        (年度の並び, r の配列)。4つの四半期がそろう年度だけを返す。
    """
    years, interest_total = fiscal_year_totals(interest, periods)
    _, liabilities_total = fiscal_year_totals(liabilities_prev, periods)
    return years, interest_total / (liabilities_total / 4) * 100


def nominal_growth(nominal_fy: np.ndarray) -> np.ndarray:
    """名目GDPの前年度比の伸び率 g(%)。

    Args:
        nominal_fy: 年度の名目GDP(4つの四半期の合計)。最後の軸を年度とする。予測の最初の年度の
            伸び率を求めるには、その前の年度の値をつなげて渡す。

    Returns:
        最後の軸が1つ短い配列(2年度目からの伸び率)。
    """
    return (nominal_fy[..., 1:] / nominal_fy[..., :-1] - 1) * 100


# ---------------------------------------------------------------------------
# シナリオBの予算の制約(7.6節)
# ---------------------------------------------------------------------------


def tax_ratio(tax: float, nominal: float) -> float:
    """T/Y = 2025年度の国の一般会計税収 ÷ 名目GDP(どちらも年度の値、比)。"""
    return tax / nominal


@dataclass(frozen=True)
class GapStep:
    """Δ^会計 の1期分の更新の結果(7.6節)。

    債務の増え方の内訳として示す累計は、application の projection が spending・tax・interest を
    期ごとに足し上げて求める。

    Attributes:
        spending: 上乗せ分の支出 (g^B_t − g^A_t)。
        tax: 景気がよくなって増える税収 T/Y × [e0 (Y^B_t − Y^A_t) + e1 (Y^B_{t-4} − Y^A_{t-4})]。
            Δ^会計 からは差し引く(増えた税収の分だけ、新たに発行する国債が少なくて済む)。
        interest: 利払いの増加 (ネットの利払い費^B_t − ネットの利払い費^A_t)。
        gap: 更新した Δ^会計_t = Δ^会計_{t-1} + spending − tax + interest。
    """

    spending: Array
    tax: Array
    interest: Array
    gap: Array


def accounting_gap(
    gap_prev: Array,
    spending_diff: Array,
    gdp_diff: Array,
    gdp_diff_lag4: Array,
    interest_diff: Array,
    tax_to_gdp: float,
    e0: float,
    e1: float,
) -> GapStep:
    """Δ^会計 を1期分更新し、増えた分を3つの内訳とあわせて返す。

    Δ^会計_t = Δ^会計_{t-1} + (g^B_t − g^A_t) − T/Y × [e0 (Y^B_t − Y^A_t) + e1 (Y^B_{t-4} − Y^A_{t-4})]
               + (ネットの利払い費^B_t − ネットの利払い費^A_t)
    予測の起点(2026Q2)では Δ^会計 = 0 とする。

    Args:
        gap_prev: Δ^会計_{t-1}。
        spending_diff: 2つの処置変数の差(B−A)の合計。
        gdp_diff: 名目GDPの差(B−A)。
        gdp_diff_lag4: 4期前の名目GDPの差。予測期間より前の期は、両シナリオとも実績であるため0。
        interest_diff: ネットの利払い費の差(B−A)。
        tax_to_gdp: T/Y。
        e0, e1: 税収弾性値のうち、同じ年度に入る分と翌年度に遅れて入る分。
    """
    tax_increase = tax_to_gdp * (e0 * gdp_diff + e1 * gdp_diff_lag4)
    return GapStep(
        spending=spending_diff,
        tax=tax_increase,
        interest=interest_diff,
        gap=gap_prev + spending_diff - tax_increase + interest_diff,
    )


def debt_b(debt_a: Array, gap: Array) -> Array:
    """シナリオBの債務残高 D^B_t = D^A_t + Δ^会計_t。"""
    return debt_a + gap


# ---------------------------------------------------------------------------
# 税収弾性値(7.6節)
# ---------------------------------------------------------------------------


def tax_hike_fiscal_years() -> dict[str, tuple[int, ...]]:
    """税収弾性値の推定に置く、消費税率の引き上げダミーごとの1とする年度。

    引き上げの四半期が入る年度を1とする。引き上げが年度の初め(Q2)でなければ、増税の効果が
    2年度にまたがるため、次の年度も1とする(1997年度、2014年度、2019・2020年度)。
    引き上げの時期は、VAR のダミー変数と同じ core.dummies.TAX_HIKES から求める。
    """
    years = {}
    for d in TAX_HIKES:
        fy = fiscal_year(d.quarter)
        years[d.spec.name] = (fy,) if d.quarter.quarter == 2 else (fy, fy + 1)
    return years


def rescale_elasticity(e0: float, e1: float, total: float) -> tuple[float, float]:
    """e0 と e1 の比を保ったまま、合計が total になるように割り振る(7.6節の感度分析)。

    比べる税収弾性値(1.2と1.0)や、推定値の95%信頼区間の両端を用いる場合に使う。
    """
    if np.isclose(e0 + e1, 0):
        raise ValueError("e0 + e1 が0のため、比を保って割り振れない")
    scale = total / (e0 + e1)
    return e0 * scale, e1 * scale
