"""2つのシナリオをまとめて予測し、事後計算を行うまでの共通の処理(README 3章、Research-Spec.md 6.5節・7.5節・7.6節)。

forecast(本体)と sensitivity(感度分析)の両方が使い、2つの段階で予測の仕方が食い違わないようにする。
誤差を0にした経路を要因に分けるとき(decompose_scenarios。7.6節・7.7節)も、予測と同じ1期ごとの処理を通す。
保存した推定の結果を読み直す段階(forecast --drivers と sensitivity)が、forecast の記録と照らす処理(check_fit)も
ここに置く。

- ネットの利払い費の計算で2026Q2時点に固定する値(InterestBase)を、処理済みのデータと取得先から組み立てる。
  - VARの変数(債務残高、日銀保有割合、10年物国債の金利、名目実効為替レート)は、予測の経路と同じ
    処理済みのデータ(levels.csv。季節調整をかけた後の、元の水準の値)から取る(6.5.3「用いるデータ」)。
  - VARの外の値(国庫短期証券、当座預金、日銀券、財投の貸付金、外貨準備とドル円の相場、外貨準備の利回り、
    平均利率、借換債、普通国債の残高)は、取得先の実績のまま用いる。
- 金額はすべて兆円にそろえる。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from application.ports import DataSource, FittedModel, StepHook
from core import accounting as ac
from core.dummies import DUMMIES, Dummy
from core.period import fiscal_year
from core.timeline import FULL_SAMPLE
from core.variable_spec import Form, Role, VariableSpec

ORIGIN = FULL_SAMPLE[-1]
"""予測の起点(2026Q2)。2026Q2時点で固定する値は、この四半期の値をとる。"""

TRILLION_PER_100M_YEN = 1e-4
"""億円を兆円にする倍率。"""
TRILLION_PER_MILLION_YEN = 1e-6
"""百万円を兆円にする倍率。"""

AVG_RATE_SOURCE, AVG_RATE_KEY, AVG_RATE_COLUMN = "mof_avg_rate", "rate", "rate"
"""普通国債の利率加重平均(年度末、%)。"""
ISSUANCE_SOURCE, ISSUANCE_KEY, REFUNDING_COLUMN = "mof_issuance", "refunding", "借換債"
"""国債発行計画の借換債の発行額(億円)。"""
BY_RATE_SOURCE, BY_RATE_KEY = "mof_jgb_by_rate", "outstanding"
TOTAL_COLUMN, DISCOUNT_COLUMN = "合計", "無利子"
"""普通国債の年度末の残高と、そのうち割引国債(無利子の分)の残高(億円)。"""
BOJ_SOURCE = "boj"
BILLS_DB, BILLS_ALL, BILLS_BOJ = "PF02", "PFGD@01", "PFGD@04"
"""政府債務の国庫短期証券の全体と、そのうち日本銀行の保有分(億円、月末)。"""
BOJ_HOLDINGS = "PFGD220"
"""政府債務の所有者別の「日本銀行」の額(内国債と国庫短期証券の合計、億円、月末)。日銀保有割合の分子と同じ。"""
CURRENT_ACCOUNT_DB, CURRENT_ACCOUNT, BANKNOTES = "BS01", "MABJML11", "MABJML1"
"""日本銀行勘定の当座預金と発行銀行券(億円、月末)。"""
FLOOR_START = pd.Period("1998-06", freq="M")
"""下限の比 m を求める最初の四半期末の月。発行銀行券は1998年4月からしかない(7.4.4節「下限」)。"""
FX_DB, USDJPY_MONTH_END = "FM08", "FXERM08"
"""ドル円の相場(東京市場 17時時点の月末の値、円)。"""
FILP_SOURCE, FILP_KEY, FILP_ROW, FILP_COLUMN = "mof_filp", "zaiyuu0806", "貸付金", "金額"
"""財政融資資金の貸付金(億円)。"""
RESERVES_SOURCE, RESERVES_KEY, RESERVES_ROW, RESERVES_COLUMN = "mof_fx_reserves", "reserves0806", "１．外貨", "金額"
"""外貨準備のうち「外貨」(証券と預金、百万ドル)。"""
FX_FUND_SOURCE, FX_FUND_KEY, FX_FUND_ROW = "mof_fx_fund", "gaitametokkai", "運用資産利回り"
"""外国為替資金特別会計の運用資産利回り(比率)。列は年度の名前。"""
FX_FUND_COLUMN = "令和7年度"

DEBT, BOJ_SHARE, JGB10Y, NEER = "debt", "boj_share", "jgb10y", "neer"
"""処理済みのデータの変数の名前。"""

SOURCE_NAMES = (
    AVG_RATE_SOURCE,
    ISSUANCE_SOURCE,
    BY_RATE_SOURCE,
    BOJ_SOURCE,
    FILP_SOURCE,
    RESERVES_SOURCE,
    FX_FUND_SOURCE,
)
"""ここで読む取得先の名前。"""


def interest_base(levels: pd.DataFrame, sources: Mapping[str, DataSource]) -> ac.InterestBase:
    """ネットの利払い費の計算で2026Q2時点に固定する値を組み立てる(6.5.3)。

    Args:
        levels: 季節調整をかけた後の、元の水準の過去の系列(data/processed/levels.csv)。最後の期が2026Q2。
        sources: 取得先の名前から DataSource への対応。SOURCE_NAMES をすべて含む。
    """
    if levels.index[-1] != ORIGIN:
        raise ValueError(f"処理済みのデータの最後の期が {levels.index[-1]} で、予測の起点 {ORIGIN} でない")
    if ORIGIN.quarter != 2:
        raise ValueError("平均利率の出発点は、年度末(Q1)の公表値から1期進めて作るため、起点は Q2 に限る")
    previous = ORIGIN - 1
    month, previous_month = _month_end(ORIGIN), _month_end(previous)
    year = fiscal_year(ORIGIN)

    # φ：その年度の借換債から、前年度末の割引国債の残高(割引短期国債の発行額の代わり)を除く
    refunding = _by_year(sources[ISSUANCE_SOURCE].load(ISSUANCE_KEY)[REFUNDING_COLUMN], year, "借換債")
    outstanding = sources[BY_RATE_SOURCE].load(BY_RATE_KEY)
    total = _by_year(outstanding[TOTAL_COLUMN], year - 1, "普通国債の残高")
    discount = _by_year(outstanding[DISCOUNT_COLUMN], year - 1, "割引国債の残高")
    phi = ac.refinancing_share(refunding, discount, total, discount)

    # 国庫短期証券：r̄ の更新には日銀保有分を含む全体、①a・①b には日銀以外の分
    bills = sources[BOJ_SOURCE].load(BILLS_DB)
    bills_all = _at(bills[BILLS_ALL], month, "国庫短期証券") * TRILLION_PER_100M_YEN
    bills_all_prev = _at(bills[BILLS_ALL], previous_month, "国庫短期証券") * TRILLION_PER_100M_YEN
    bills_outside = bills_all - _at(bills[BILLS_BOJ], month, "日銀保有の国庫短期証券") * TRILLION_PER_100M_YEN

    # r̄：前の年度末(Q1)の公表値から、起点の1期だけ進める
    rate_prev = _by_year(sources[AVG_RATE_SOURCE].load(AVG_RATE_KEY)[AVG_RATE_COLUMN], year - 1, "平均利率")
    debt = levels[DEBT]
    average_rate = ac.update_average_rate(
        rate_prev,
        debt[previous],
        debt[ORIGIN],
        levels.loc[ORIGIN, JGB10Y],
        phi,
        bills_all_prev,
        bills_all,
    )

    accounts = sources[BOJ_SOURCE].load(CURRENT_ACCOUNT_DB)
    current_account = _at(accounts[CURRENT_ACCOUNT], month, "当座預金") * TRILLION_PER_100M_YEN

    # 日銀保有割合の下限の m × N(7.4.4節「下限」)。m は起点までの四半期末の最小値、N は起点の日銀券
    banknotes = _at(accounts[BANKNOTES], month, "日銀券") * TRILLION_PER_100M_YEN
    ratio = ac.holdings_floor_ratio(
        bills[BOJ_HOLDINGS].loc[FLOOR_START:month], accounts[BANKNOTES].loc[FLOOR_START:month]
    )
    loans = _row(sources[FILP_SOURCE].load(FILP_KEY), FILP_ROW, FILP_COLUMN, "財投の貸付金") * TRILLION_PER_100M_YEN
    usd = _row(sources[RESERVES_SOURCE].load(RESERVES_KEY), RESERVES_ROW, RESERVES_COLUMN, "外貨準備")
    usdjpy = _at(sources[BOJ_SOURCE].load(FX_DB)[USDJPY_MONTH_END], month, "ドル円の相場")
    fx_rate = _row(sources[FX_FUND_SOURCE].load(FX_FUND_KEY), FX_FUND_ROW, FX_FUND_COLUMN, "運用資産利回り")

    return ac.InterestBase(
        average_rate=float(average_rate),
        refinancing_share=float(phi),
        current_account_ratio=float(
            ac.current_account_ratio(current_account, levels.loc[ORIGIN, BOJ_SHARE], debt[ORIGIN])
        ),
        bills=float(bills_outside),
        fiscal_loans=float(loans),
        fx_reserves=float(usd * usdjpy * TRILLION_PER_MILLION_YEN),
        exchange_rate=float(levels.loc[ORIGIN, NEER]),
        fx_yield=float(fx_rate * 100),
        holdings_floor=float(ratio * banknotes),
    )


def _month_end(quarter: pd.Period) -> pd.Period:
    """四半期の最後の月。"""
    return quarter.asfreq("M", how="end")


def _at(series: pd.Series, month: pd.Period, name: str) -> float:
    """月次の系列から、その月の値を取り出す。欠けていれば止める。"""
    value = series.get(month)
    if value is None or pd.isna(value):
        raise ValueError(f"{name}：{month} の値がない")
    return float(value)


def _by_year(series: pd.Series, year: int, name: str) -> float:
    """年度の系列(索引は年度の Period か int)から、その年度の値を取り出す。欠けていれば止める。"""
    years = [p.year if isinstance(p, pd.Period) else int(p) for p in series.index]
    by_year = pd.Series(series.to_numpy(dtype=float), index=years)
    value = by_year.get(year)
    if value is None or pd.isna(value):
        raise ValueError(f"{name}：{year}年度の値がない")
    return float(value)


def _row(table: pd.DataFrame, row: str, column: str, name: str) -> float:
    """行の名前と列の名前で表の値を取り出す。欠けていれば止める。"""
    if row not in table.index or column not in table.columns:
        raise ValueError(f"{name}：表に行「{row}」か列「{column}」がない")
    value = table.loc[row, column]
    if pd.isna(value):
        raise ValueError(f"{name}：行「{row}」・列「{column}」の値がない")
    return float(value)


# ---------------------------------------------------------------------------
# 予測と事後計算(6.5節、7.5節、7.6節)
# ---------------------------------------------------------------------------

SCENARIO_A, SCENARIO_B = "A", "B"
SCENARIOS = (SCENARIO_A, SCENARIO_B)
DIFFERENCE = "B-A"
"""要約で、2つのシナリオの差(組ごとに B − A をとったもの)を表す名前。"""

REAL_GDP, DEFLATOR, POLICY_RATE = "real_gdp", "gdp_deflator", "policy_rate"
"""名目GDPと利払い費の計算に用いる、処理済みのデータの変数の名前(ほかは上の DEBT など)。"""

QUANTILES = (0.05, 0.5, 0.95)
"""要約に示す分位点。中央値と90%区間(7.5節)。"""

INTEREST_PARTS = ("bonds", "bills", "reserves", "assets")
"""ネットの利払い費の内訳(①a、①b、②、③。core.accounting.InterestCost の名前)。"""


@dataclass(frozen=True)
class Elasticity:
    """予算の制約に用いる税収弾性値と T/Y(7.6節)。感度分析では替えた値を渡す。"""

    e0: float
    e1: float
    tax_to_gdp: float


@dataclass(frozen=True)
class ProjectionInputs:
    """予測期間に入れる値(元の水準)。

    Attributes:
        exogenous: 外生変数(両シナリオに共通)。行は予測期間の四半期、列は変数。
        treatments: シナリオ名(A・B)から処置変数の値への対応。行と列は exogenous と同じ形で、列は処置変数。
            単位は処置変数の系列の単位(兆円の四半期の額)。
    """

    exogenous: pd.DataFrame
    treatments: Mapping[str, pd.DataFrame]


def scenario_treatments(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """treatment.csv の形(行は (四半期, 変数)、列は extension・addon)から、シナリオごとの処置変数の表を作る。

    シナリオAは延長分、シナリオBは延長分＋上乗せ分(5章)。
    """
    extension = table["extension"].unstack("variable")
    total = (table["extension"] + table["addon"]).unstack("variable")
    order = list(dict.fromkeys(table.index.get_level_values("variable")))
    return {SCENARIO_A: extension[order], SCENARIO_B: total[order]}


def futures(
    specs: Sequence[VariableSpec],
    inputs: ProjectionInputs,
    log100: Callable[[pd.Series], pd.Series],
    dummy_series: Callable[[Dummy, pd.PeriodIndex], pd.Series],
) -> dict[str, pd.DataFrame]:
    """シナリオごとに、予測期間の外生変数・処置変数・ダミー変数を、モデルに入れる形にした表を作る。

    ダミー変数は予測期間ではすべて0になる(core.dummies の一覧から作る)。
    """
    index = inputs.exogenous.index
    out = {}
    for scenario in SCENARIOS:
        treatment = inputs.treatments[scenario]
        if not treatment.index.equals(index):
            raise ValueError(f"シナリオ{scenario}の処置変数と外生変数の四半期がそろっていない")
        columns = {}
        for spec in specs:
            if spec.role is Role.EXOGENOUS:
                series = inputs.exogenous[spec.name]
            elif spec.role is Role.TREATMENT:
                series = treatment[spec.name]
            else:
                continue
            columns[spec.name] = log100(series.rename(spec.name)) if spec.form is Form.LOG100 else series
        for dummy in DUMMIES:
            columns[dummy.spec.name] = dummy_series(dummy, index)
        out[scenario] = pd.DataFrame(columns, index=index)
    return out


@dataclass(frozen=True)
class ProjectionOptions:
    """予測の仕方の切り替え。本体は既定の値。感度分析では替えた値を渡す。

    Attributes:
        replace_debt_b: シナリオBの債務残高を、1期ごとに予算の制約で置き換え、次の期のラグにするか(7.6節)。
            偽にすると、付録の「VARだけで求めた債務残高の差」になる。Δ^会計 とその内訳は記録するが、
            VARの経路には戻さない。
        clip_in_var: 日銀保有割合の扱い(7.4.4節「日銀保有割合の下限と上限」)。VARの中で毎期、日銀保有割合を下限〜100%に収め、次の期のラグにもその値を用いるか。
            偽にすると、感度分析の「VARの中では切り詰めない場合」になる。
        same_holdings_as_a: 利払い費とネットの負債の計算で、シナリオBの日銀の保有額をAと同じとするか
            (h^B' = h^A × D^A ÷ D^B)。真にすると、感度分析の「Bでも日銀の保有額をAと同じとする場合」になる。
    """

    replace_debt_b: bool = True
    clip_in_var: bool = True
    same_holdings_as_a: bool = False


class _BudgetConstraint:
    """1期ごとに、利払い費と平均利率を進め、シナリオBの債務残高を予算の制約で置き換える(7.6節の手順)。

    日銀保有割合は、VARの中で毎期、下限〜100%に収める(options.clip_in_var。7.4.4節)。下限の D_t には、
    置き換えた後の債務残高(Bは D^B_t)を用いる。利払い費とネットの負債の計算に入れる直前にも、同じ範囲に収める。
    下限・上限に当たった組は、収める前の値で記録する(bounds)。

    simulate が1期ごとに呼ぶ(ports.StepHook)。期をまたいで持ち越す値(前の期の残高・日銀保有割合・為替・
    平均利率、Δ^会計 とその内訳の累計、名目GDPの差)はここで持つ。記録した値は records に入る。
    """

    def __init__(
        self,
        endogenous: Sequence[str],
        forms: Mapping[str, Form],
        levels: pd.DataFrame,
        spending_diff: np.ndarray,
        base: ac.InterestBase,
        elasticity: Elasticity,
        options: ProjectionOptions,
        n_draws: int,
        horizon: int,
    ) -> None:
        self.index = {name: i for i, name in enumerate(endogenous)}
        self.forms = forms
        self.spending_diff = spending_diff
        self.base = base
        self.elasticity = elasticity
        self.options = options
        last = levels.loc[ORIGIN]
        start = {
            "debt": np.full(n_draws, last[DEBT]),
            "share": np.full(n_draws, last[BOJ_SHARE]),
            "neer": np.full(n_draws, last[NEER]),
            "rate": np.full(n_draws, base.average_rate),
        }
        self.prev = {s: dict(start) for s in SCENARIOS}
        self.gap = np.zeros(n_draws)
        self.cumulative = {"spending": np.zeros(n_draws), "tax": np.zeros(n_draws), "interest": np.zeros(n_draws)}
        self.gdp_diffs: list[np.ndarray] = []
        shape = (n_draws, horizon)
        per_scenario = ("nominal_gdp", "average_rate", "net_liabilities_prev", *(f"interest_{p}" for p in INTEREST_PARTS))
        self.records = {name: {s: np.empty(shape) for s in SCENARIOS} for name in per_scenario}
        self.gap_records = {name: np.empty(shape) for name in ("gap", "gap_spending", "gap_tax", "gap_interest")}
        self.at_bound = {s: np.empty(shape, dtype=bool) for s in SCENARIOS}

    def _level(self, path: np.ndarray, step: int, name: str) -> np.ndarray:
        return to_level(path[:, step, self.index[name]], self.forms[name])

    def __call__(self, step: int, paths: Mapping[str, np.ndarray]) -> None:
        values = {}
        for s in SCENARIOS:
            path = paths[s]
            real, deflator = self._level(path, step, REAL_GDP), self._level(path, step, DEFLATOR)
            values[s] = {
                "debt": self._level(path, step, DEBT),
                "share": self._level(path, step, BOJ_SHARE),
                "neer": self._level(path, step, NEER),
                "yield": self._level(path, step, JGB10Y),
                "policy": self._level(path, step, POLICY_RATE),
                "nominal": ac.nominal_gdp(real, deflator),
            }
        # 1. 利払い費(期首の残高と平均利率、その期の政策金利)。B の期首の残高は置き換えた値
        interest = {}
        for s in SCENARIOS:
            prev, now = self.prev[s], values[s]
            share = self._share_for_interest(s)
            interest[s] = ac.net_interest(prev["debt"], share, prev["rate"], now["policy"], prev["neer"], self.base)
            self.records["net_liabilities_prev"][s][:, step] = ac.net_liabilities(
                prev["debt"], share, prev["neer"], self.base
            )
        # 2. Δ^会計 と D^B_t。4期前の名目GDPの差は、予測期間より前なら0(両シナリオとも実績)
        gdp_diff = values[SCENARIO_B]["nominal"] - values[SCENARIO_A]["nominal"]
        lag4 = self.gdp_diffs[step - 4] if step >= 4 else np.zeros_like(gdp_diff)
        self.gdp_diffs.append(gdp_diff)
        e = self.elasticity
        change = ac.accounting_gap(
            self.gap,
            self.spending_diff[step],
            gdp_diff,
            lag4,
            interest[SCENARIO_B].total - interest[SCENARIO_A].total,
            e.tax_to_gdp,
            e.e0,
            e.e1,
        )
        self.gap = change.gap
        for name in self.cumulative:
            self.cumulative[name] = self.cumulative[name] + np.broadcast_to(getattr(change, name), self.gap.shape)
        debt_b = ac.debt_b(values[SCENARIO_A]["debt"], self.gap)
        if (debt_b <= 0).any():
            raise ValueError(f"予測の{step + 1}期目に、シナリオBの債務残高が0以下になる組がある")
        # 3. B の債務残高を置き換え、次の期のラグにする(モデルに入れる形に戻す)
        if self.options.replace_debt_b:
            values[SCENARIO_B]["debt"] = debt_b
            position = self.index[DEBT]
            paths[SCENARIO_B][:, step, position] = _to_model(debt_b, self.forms[DEBT])
        # 日銀保有割合を下限〜100%に収め、次の期のラグにする。下限の D_t は置き換えた後の債務残高
        for s in SCENARIOS:
            raw = values[s]["share"]
            clipped = ac.clip_boj_share(raw, values[s]["debt"], self.base.holdings_floor)
            self.at_bound[s][:, step] = clipped != raw
            if self.options.clip_in_var:
                values[s]["share"] = clipped
                paths[s][:, step, self.index[BOJ_SHARE]] = _to_model(clipped, self.forms[BOJ_SHARE])
        # 4. 平均利率の更新(予測期間は国庫短期証券の全体を S で固定する)
        for s in SCENARIOS:
            prev, now = self.prev[s], values[s]
            rate = ac.update_average_rate(
                prev["rate"], prev["debt"], now["debt"], now["yield"], self.base.refinancing_share,
                self.base.bills, self.base.bills,
            )
            self.records["nominal_gdp"][s][:, step] = now["nominal"]
            self.records["average_rate"][s][:, step] = rate
            for part in INTEREST_PARTS:
                self.records[f"interest_{part}"][s][:, step] = np.broadcast_to(getattr(interest[s], part), rate.shape)
            self.prev[s] = {"debt": now["debt"], "share": now["share"], "neer": now["neer"], "rate": rate}
        self.gap_records["gap"][:, step] = self.gap
        for name, value in self.cumulative.items():
            self.gap_records[f"gap_{name}"][:, step] = value

    def _share_for_interest(self, scenario: str) -> np.ndarray:
        """利払い費とネットの負債の計算に入れる、期首の日銀保有割合(7.4.4節)。

        下限〜100%に収めて渡す。options.same_holdings_as_a が真なら、Bは「Aの日銀の保有額 ÷ Bの債務残高」に
        置き換えてから収める。下限の D_t は、その計算に用いる期首の債務残高(Bは D^B)。
        """
        prev = self.prev[scenario]
        share = prev["share"]
        if scenario == SCENARIO_B and self.options.same_holdings_as_a:
            a = self.prev[SCENARIO_A]
            share = a["share"] * a["debt"] / prev["debt"]
        return ac.clip_boj_share(share, prev["debt"], self.base.holdings_floor)


def _budget_hook(
    specs: Sequence[VariableSpec],
    levels: pd.DataFrame,
    inputs: ProjectionInputs,
    base: ac.InterestBase,
    elasticity: Elasticity,
    options: ProjectionOptions,
) -> tuple[StepHook, dict[str, "_BudgetConstraint"]]:
    """simulate・decompose に渡す1期ごとの処理と、その状態を入れる辞書(最初の期の処理で "c" に入る)。

    組の数は、実際に予測してみるまで分からないため、最初の期の処理で _BudgetConstraint を作る。
    """
    if levels.index[-1] != ORIGIN:
        raise ValueError(f"処理済みのデータの最後の期が {levels.index[-1]} で、予測の起点 {ORIGIN} でない")
    endogenous = [s.name for s in specs if s.role is Role.ENDOGENOUS]
    forms = {s.name: s.form for s in specs}
    treatments = [s.name for s in specs if s.role is Role.TREATMENT]
    spending_diff = (inputs.treatments[SCENARIO_B][treatments] - inputs.treatments[SCENARIO_A][treatments]).sum(axis=1)
    state: dict[str, _BudgetConstraint] = {}

    def hook(step: int, paths: Mapping[str, np.ndarray]) -> None:
        if step == 0:
            n_draws = paths[SCENARIO_A].shape[0]
            state["c"] = _BudgetConstraint(
                endogenous, forms, levels, spending_diff.to_numpy(), base, elasticity, options, n_draws,
                len(inputs.exogenous),
            )
        state["c"](step, paths)

    return hook, state


def project(
    fit: FittedModel,
    specs: Sequence[VariableSpec],
    levels: pd.DataFrame,
    inputs: ProjectionInputs,
    base: ac.InterestBase,
    elasticity: Elasticity,
    log100: Callable[[pd.Series], pd.Series],
    dummy_series: Callable[[Dummy, pd.PeriodIndex], pd.Series],
    options: ProjectionOptions = ProjectionOptions(),
) -> xr.Dataset:
    """シナリオA・Bをまとめて予測し、シナリオBの債務残高を予算の制約で置き換え、事後計算を行う。

    Args:
        fit: 推定を終えたモデル。
        specs: 推定に用いた変数(ダミー変数を除く)の宣言。内生変数の並びは推定のときと同じ。
        levels: 季節調整をかけた後の、元の水準の過去の系列(levels.csv)。最後の期が予測の起点。
        inputs: 予測期間に入れる値。
        base: 2026Q2時点で固定する値(interest_base)。
        elasticity: 税収弾性値と T/Y。
        log100, dummy_series: モデルに入れる形にする部品(main.py から受け取る)。
        options: 予測の仕方の切り替え。本体は既定の値(Bの債務残高を置き換え、日銀保有割合をVARの中で切り詰める)。

    Returns:
        組・四半期・年度ごとの値(make_dataset の形)。
    """
    hook, state = _budget_hook(specs, levels, inputs, base, elasticity, options)
    table = futures(specs, inputs, log100, dummy_series)
    paths = fit.simulate(table, step_hook=hook)
    endogenous = [s.name for s in specs if s.role is Role.ENDOGENOUS]
    forms = {s.name: s.form for s in specs}
    return make_dataset(paths, state["c"], endogenous, forms, levels, inputs.exogenous.index)


def decompose_scenarios(
    fit: FittedModel,
    specs: Sequence[VariableSpec],
    levels: pd.DataFrame,
    inputs: ProjectionInputs,
    base: ac.InterestBase,
    elasticity: Elasticity,
    log100: Callable[[pd.Series], pd.Series],
    dummy_series: Callable[[Dummy, pd.PeriodIndex], pd.Series],
    options: ProjectionOptions = ProjectionOptions(),
) -> Mapping[str, xr.Dataset]:
    """将来の誤差を0にし、project と同じ1期ごとの処理を通して、シナリオA・Bの経路を要因に分ける
    (7.7節「シナリオの差の要因別分解」、7.6節「VARだけの差が大きくなる理由の確かめ」)。

    置き換えと切り詰めで変わった分は、要因 FACTOR_STEP_HOOK に入る。
    引数は project と同じ。

    Returns:
        シナリオ名から FittedModel.decompose の Dataset への対応。
    """
    hook, _ = _budget_hook(specs, levels, inputs, base, elasticity, options)
    return fit.decompose(futures(specs, inputs, log100, dummy_series), step_hook=hook)


class FitMismatchError(RuntimeError):
    """読み込んだ fit.nc が、forecast が記録した推定の結果と違う。"""


def check_fit(fit_hash: str, forecast_hash: str) -> None:
    """読み込んだ fit.nc の sha256 が、forecast の記録(meta.json)と同じかを確かめる。

    保存した推定の結果を読み直す段階(forecast --drivers と sensitivity)が、古い推定のまま回し始めないため。

    Raises:
        FitMismatchError: 違う場合。
    """
    if fit_hash != forecast_hash:
        raise FitMismatchError(
            f"読み込んだ fit.nc(sha256 {fit_hash[:12]}…)が、forecast の記録({forecast_hash[:12]}…)と違う。"
            "forecast を回し直したあとに meta.json が書かれていないか、fit.nc が替わっている"
        )


def make_dataset(
    paths: Mapping[str, xr.DataArray],
    constraint: "_BudgetConstraint",
    endogenous: Sequence[str],
    forms: Mapping[str, Form],
    levels: pd.DataFrame,
    periods: pd.PeriodIndex,
) -> xr.Dataset:
    """予測した経路と1期ごとに記録した値から、事後計算をまとめた Dataset を作る。

    次元は scenario(A・B)・draw(組)・period(四半期)・fiscal_year(2027〜2031年度)・variable(内生変数)。
    Δ^会計 とその内訳はシナリオBだけの値のため、scenario の次元を持たない。
    """
    level = np.stack(
        [np.stack([to_level(paths[s].sel(variable=v).to_numpy(), forms[v]) for v in endogenous], axis=-1)
         for s in SCENARIOS]
    )
    rec = {name: np.stack([by[s] for s in SCENARIOS]) for name, by in constraint.records.items()}
    nominal = rec["nominal_gdp"]
    n_draws = nominal.shape[1]

    # 債務残高対GDP比：最初の3期は、起点までの3期の名目GDP(実績)をつなげる
    debt = level[..., list(endogenous).index(DEBT)]
    past = levels.loc[: ORIGIN].iloc[-3:]
    past_nominal = np.broadcast_to(ac.nominal_gdp(past[REAL_GDP], past[DEFLATOR]).to_numpy(), (2, n_draws, 3))
    joined = np.concatenate([past_nominal, nominal], axis=-1)
    ratio = ac.debt_to_gdp(np.concatenate([np.zeros_like(past_nominal), debt], axis=-1), joined)[..., 3:]

    # 年度：利払い費とその名目GDP比、r − g。2026年度の名目GDPは起点(実績)と予測の3期をつなげる
    interest_total = sum(rec[f"interest_{p}"] * (-1 if p == "assets" else 1) for p in INTEREST_PARTS)
    years, interest_fy = ac.fiscal_year_totals(interest_total, periods)
    parts_fy = {p: ac.fiscal_year_totals(rec[f"interest_{p}"], periods)[1] for p in INTEREST_PARTS}
    origin_nominal = float(ac.nominal_gdp(levels.loc[ORIGIN, REAL_GDP], levels.loc[ORIGIN, DEFLATOR]))
    with_origin = np.concatenate([np.full((2, n_draws, 1), origin_nominal), nominal], axis=-1)
    nominal_years, nominal_fy = ac.fiscal_year_totals(with_origin, periods.insert(0, ORIGIN))
    if list(nominal_years[1:]) != list(years):
        raise ValueError("名目GDPと利払い費の年度がそろっていない")
    _, r = ac.effective_rate(interest_total, rec["net_liabilities_prev"], periods)
    g = ac.nominal_growth(nominal_fy)
    fy_end = [str(pd.Period(f"{y + 1}Q1", freq="Q")) for y in years]
    period_labels = [str(q) for q in periods]
    position = [period_labels.index(q) for q in fy_end]
    gap = constraint.gap_records
    spending_fy = gap["gap_spending"][:, position]

    q = ("scenario", "draw", "period")
    fy = ("scenario", "draw", "fiscal_year")
    data = {
        "level": (("scenario", "draw", "period", "variable"), level),
        "boj_share_at_bound": (q, np.stack([constraint.at_bound[s] for s in SCENARIOS])),
        "nominal_gdp": (q, nominal),
        "debt_to_gdp": (q, ratio),
        "average_rate": (q, rec["average_rate"]),
        "net_liabilities_prev": (q, rec["net_liabilities_prev"]),
        "interest_total": (q, interest_total),
        **{f"interest_{p}": (q, rec[f"interest_{p}"]) for p in INTEREST_PARTS},
        "interest_fy": (fy, interest_fy),
        **{f"interest_{p}_fy": (fy, parts_fy[p]) for p in INTEREST_PARTS},
        "interest_to_gdp_fy": (fy, ac.ratio_to_gdp(interest_fy, nominal_fy[..., 1:])),
        "nominal_gdp_fy": (fy, nominal_fy[..., 1:]),
        "effective_rate_fy": (fy, r),
        "nominal_growth_fy": (fy, g),
        "rate_minus_growth_fy": (fy, r - g),
        **{name: (("draw", "period"), values) for name, values in gap.items()},
        **{f"{name}_fy": (("draw", "fiscal_year"), values[:, position]) for name, values in gap.items()},
        "tax_return_share_fy": (("draw", "fiscal_year"), np.divide(
            gap["gap_tax"][:, position] * 100, spending_fy, out=np.full_like(spending_fy, np.nan), where=spending_fy != 0
        )),
    }
    coords = {
        "scenario": list(SCENARIOS),
        "draw": np.arange(n_draws),
        "period": period_labels,
        "fiscal_year": list(years),
        "variable": list(endogenous),
    }
    return xr.Dataset(data, coords=coords)


def to_level(values: np.ndarray, form: Form) -> np.ndarray:
    """モデルに入れる形から元の単位に戻す。自然対数の100倍は exp(値/100)(7.6節の手順の2.)。"""
    return np.exp(values / 100) if form is Form.LOG100 else values


def _to_model(values: np.ndarray, form: Form) -> np.ndarray:
    """元の単位からモデルに入れる形にする(7.6節の手順の3.)。中心化は予測の手法の中で行うため、ここでは引かない。"""
    return 100 * np.log(values) if form is Form.LOG100 else values


# ---------------------------------------------------------------------------
# 要約と、範囲の端に当たった経路の割合
# ---------------------------------------------------------------------------

QUARTERLY = ("nominal_gdp", "debt_to_gdp", "average_rate", "interest_total", *(f"interest_{p}" for p in INTEREST_PARTS))
"""要約に示す、シナリオごとの四半期の値(内生変数の元の水準のほか)。"""
FISCAL_YEAR = (
    "interest_fy",
    *(f"interest_{p}_fy" for p in INTEREST_PARTS),
    "interest_to_gdp_fy",
    "nominal_gdp_fy",
    "effective_rate_fy",
    "nominal_growth_fy",
    "rate_minus_growth_fy",
)
"""要約に示す、シナリオごとの年度の値。"""
GAP = ("gap", "gap_spending", "gap_tax", "gap_interest")
"""シナリオBだけの値(Δ^会計 とその内訳の累計)。四半期と年度末の両方を示す。"""
SUMMARY_COLUMNS = ("indicator", "scenario", "period", "mean", "q05", "q50", "q95", "p_positive")


def summarize(dataset: xr.Dataset, forms: Mapping[str, Form]) -> pd.DataFrame:
    """予測分布の要約(平均、5%点・中央値・95%点。差の行は正である確率も)。

    シナリオA・Bの値と、組ごとにとった差(B − A。7.5節)を示す。正である確率(p_positive)は差の行だけに入れ、
    A・B の行は欠けた値とする。自然対数の100倍でモデルに入れた内生変数は、
    差を「何%違うか」(B ÷ A − 1 の100倍)でも示す(指標の名前の末尾に _pct)。
    Δ^会計 とその内訳はシナリオBの値として示し、年度末の値には、上乗せ分の支出の累計のうち税収の増加の
    累計の割合(tax_return_share_fy、%)を加える。
    """
    rows: list[pd.DataFrame] = []

    def add(name: str, scenario: str, values: np.ndarray, labels: Sequence) -> None:
        rows.append(_describe(values, labels, scenario == DIFFERENCE).assign(indicator=name, scenario=scenario))

    def add_scenarios(name: str, array: xr.DataArray, dim: str) -> None:
        a, b = (array.sel(scenario=s).to_numpy() for s in SCENARIOS)
        labels = list(array[dim].to_numpy())
        add(name, SCENARIO_A, a, labels)
        add(name, SCENARIO_B, b, labels)
        add(name, DIFFERENCE, b - a, labels)

    for variable in dataset["variable"].to_numpy():
        array = dataset["level"].sel(variable=variable)
        add_scenarios(str(variable), array, "period")
        if forms[str(variable)] is Form.LOG100:
            a, b = (array.sel(scenario=s).to_numpy() for s in SCENARIOS)
            add(f"{variable}_pct", DIFFERENCE, (b / a - 1) * 100, list(array["period"].to_numpy()))
    for name in QUARTERLY:
        add_scenarios(name, dataset[name], "period")
    for name in FISCAL_YEAR:
        add_scenarios(name, dataset[name], "fiscal_year")
    for name in GAP:
        add(name, SCENARIO_B, dataset[name].to_numpy(), list(dataset["period"].to_numpy()))
    for name in (*(f"{g}_fy" for g in GAP), "tax_return_share_fy"):
        add(name, SCENARIO_B, dataset[name].to_numpy(), list(dataset["fiscal_year"].to_numpy()))
    return pd.concat(rows, ignore_index=True)[list(SUMMARY_COLUMNS)]


def _describe(values: np.ndarray, labels: Sequence, with_positive: bool) -> pd.DataFrame:
    """(組, 期) の配列を、期ごとの平均・分位点にする。欠けた値は除いて数える。

    with_positive が真(差の行)なら、正である確率も求める。そうでなければ p_positive は欠けた値とする。
    """
    q = np.nanquantile(values, QUANTILES, axis=0)
    valid = ~np.isnan(values)
    positive = np.where(valid, values > 0, False).sum(axis=0) / valid.sum(axis=0)
    return pd.DataFrame(
        {
            "period": [str(label) for label in labels],
            "mean": np.nanmean(values, axis=0),
            "q05": q[0],
            "q50": q[1],
            "q95": q[2],
            "p_positive": positive if with_positive else np.nan,
        }
    )


BOUNDS_COLUMNS = ("scenario", "period", "boj_share_at_bound", "policy_rate_below_min")


def bounds(dataset: xr.Dataset, levels: pd.DataFrame) -> pd.DataFrame:
    """範囲の端に当たった経路の割合を、シナリオ・四半期ごとに求める(7.4.4節)。

    - boj_share_at_bound：日銀保有割合が下限または上限に当たった組の割合(収める前の値で数える)。
    - policy_rate_below_min：政策金利が推定に用いた期間の最小値を下回った組の割合。
    """
    floor = levels[POLICY_RATE].min()
    rows = []
    for s in SCENARIOS:
        at_bound = dataset["boj_share_at_bound"].sel(scenario=s).to_numpy()
        policy = dataset["level"].sel(scenario=s, variable=POLICY_RATE).to_numpy()
        rows.append(
            pd.DataFrame(
                {
                    "scenario": s,
                    "period": dataset["period"].to_numpy(),
                    "boj_share_at_bound": at_bound.mean(axis=0),
                    "policy_rate_below_min": (policy < floor).mean(axis=0),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)[list(BOUNDS_COLUMNS)]
