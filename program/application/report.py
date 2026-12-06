"""report 段階：推定より後の段階(validate・forecast・sensitivity)の結果を、論文の図表にする(README 3章)。

- 図表を作る前に、結果どうしが食い違っていないかを確かめる。
  - 感度分析のどの場合も、forecast と同じ推定の結果(fit.nc のハッシュ値)から予測したか。forecast だけを
    回し直すと目印が変わるため、古い推定にもとづく感度分析が本体と並べて図表にされるのを防ぐ。
  - シナリオの差の要因別分解の表(forecast --drivers)が、forecast と同じ推定の結果から作られたか。
  - forecast が用いたハイパーパラメータが、validate で選んだものと同じか。選び直したのに forecast を
    回し直していない場合に気づくため。
  - 感度分析の場合が、run.toml の設定から決まる場合とちょうど同じだけそろっているか。
- 表の中身(どの指標・期・列を載せるか)と図に描くものはここで決める。LaTeX と CSV に書く部品、
  図を描く部品は実装が1つのため ports で宣言せず、main.py から関数として受け取る。
- 表の形は describe.Table を用いる(describe と書式をそろえるため)。
- 表と図は、どれを論文のどこに載せるかを決めずにすべて作る。載せるものは thesis/main.tex の \\input で選ぶ。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from application import forecast as forecast_stage
from application import projection, sensitivity
from application.describe import Table
from application.ports import (
    FACTOR_CONSTANT,
    FACTOR_DUMMIES,
    FACTOR_EXOGENOUS,
    FACTOR_LAGS,
    FACTOR_OWN_LAGS,
    FACTOR_STEP_HOOK,
    FACTOR_TREATMENT,
    factor_name,
)
from application.validate import BVAR, HYPERPARAM_COLUMNS, SELECTION, TEST
from core import accounting as ac
from core.period import fiscal_years
from core.timeline import FORECAST, FULL_SAMPLE
from core.variable_spec import Form, Role, VariableSpec


class ReportMismatchError(RuntimeError):
    """図表にする結果どうしが食い違っている。"""


# ---------------------------------------------------------------------------
# 受け取るもの
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidateResults:
    """results/validate/ の結果。

    Attributes:
        test_summary: test_summary.csv。
        selection: selection.csv。
        selected: selected.json(p, q_g, lam, theta)。
        scores: scores.csv。
        quantiles: quantiles.csv。
        diagnostics: diagnostics.csv。
        rejected_diagnostics: rejected_diagnostics.csv。
        check: seeds/check.json。
        drivers: drivers.csv(外れの要因の確かめ。4章の5.)。
        driver_paths: driver_paths.csv。
        driver_coefficients: driver_coefficients.csv。
    """

    test_summary: pd.DataFrame
    selection: pd.DataFrame
    selected: Mapping[str, float]
    scores: pd.DataFrame
    quantiles: pd.DataFrame
    diagnostics: pd.DataFrame
    rejected_diagnostics: pd.DataFrame
    check: Mapping
    drivers: pd.DataFrame
    driver_paths: pd.DataFrame
    driver_coefficients: pd.DataFrame


@dataclass(frozen=True)
class ProjectionResults:
    """forecast、または感度分析の1つの場合の結果。

    Attributes:
        summary: summary.csv。期(period)は文字列で持つ。
        bounds: bounds.csv。
        meta: meta.json。
        paths: paths.nc。組ごとの値から求める表(日銀の保有額、長短金利差)に用いるため、forecast だけが持つ。
            感度分析の場合は None とし、12通り分(1GB 余り)を読み込まずに済ませる。
        addon_annual: 上乗せ分の年度ごとの額(addon_annual.csv)。本体は data/scenarios/ のもの、
            感度分析は処置変数を替えた場合だけ。
        treatment: 処置変数の値の内訳(treatment.csv)。両シナリオの処置変数の年度の表に用いるため、
            forecast だけが持つ(data/scenarios/ のもの)。
        drivers: 要因に分けた表。forecast はシナリオの差の要因別分解の表(表の名前 forecast.DRIVER_TABLES → 表。
            results/forecast/drivers/)、感度分析は VARだけの差が大きくなる理由の確かめの表(表の名前
            sensitivity.DRIVER_TABLES → 表。var_only_debt だけが持つ)。
        drivers_meta: forecast の drivers を作ったときの meta.json(用いた fit.nc の sha256)。forecast だけが持つ。
    """

    summary: pd.DataFrame
    bounds: pd.DataFrame
    meta: Mapping
    paths: xr.Dataset | None = None
    addon_annual: pd.DataFrame | None = None
    treatment: pd.DataFrame | None = None
    drivers: Mapping[str, pd.DataFrame] | None = None
    drivers_meta: Mapping | None = None


# ---------------------------------------------------------------------------
# 図の中身(描く部品は adapters/plots/bands.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Band:
    """1つの系列の帯。索引は横軸の目盛りの名前(期や年度の文字列)。

    Attributes:
        label: 凡例の名前。
        median: 中央値。
        lower, upper: 外側の帯(90%区間)。None なら帯を描かない。
        inner_lower, inner_upper: 内側の帯(50%区間)。None なら描かない。
    """

    label: str
    median: pd.Series
    lower: pd.Series | None = None
    upper: pd.Series | None = None
    inner_lower: pd.Series | None = None
    inner_upper: pd.Series | None = None


@dataclass(frozen=True)
class BandPanel:
    """1つの枠。

    Attributes:
        title: 枠の題。
        unit: 縦軸の名前。
        labels: 横軸の目盛りの名前を、左からの順に並べたもの。帯と実績はこの中の名前を索引に持つ。
        bands: 描く帯。
        actual: 実績(過去の値)。None なら描かない。
        zero_line: 0 の横線を引くか。
        tick_every: 横軸の目盛りの名前を何個おきに書くか。
    """

    title: str
    unit: str
    labels: tuple[str, ...]
    bands: tuple[Band, ...]
    actual: pd.Series | None = None
    zero_line: bool = False
    tick_every: int = 1


@dataclass(frozen=True)
class BandFigure:
    """帯の図。row_height は枠の1行の高さ(インチ)で、None なら描く部品の既定の高さにする。"""

    name: str
    panels: tuple[BandPanel, ...]
    columns: int
    row_height: float | None = None


@dataclass(frozen=True)
class IntervalPanel:
    """点(中央値)と横棒(90%区間)を、場合ごとに縦に並べる枠。

    Attributes:
        rows: 列 label・q05・q50・q95・group を持つ表。上から順に描く。group が変わるところで間を空ける。
    """

    title: str
    unit: str
    rows: pd.DataFrame


@dataclass(frozen=True)
class IntervalFigure:
    name: str
    panels: tuple[IntervalPanel, ...]
    columns: int


@dataclass(frozen=True)
class Outputs:
    """report が書くもの(results/report/)。

    Attributes:
        write_table: 表を LaTeX(丸める)と CSV(丸めない)で書く。Table.name はフォルダを含めてよい。
        plot_bands: 帯の図を書く。
        plot_intervals: 点と横棒の図を書く。
    """

    write_table: Callable[[Table], None]
    plot_bands: Callable[[BandFigure], None]
    plot_intervals: Callable[[IntervalFigure], None]


# ---------------------------------------------------------------------------
# 決まり
# ---------------------------------------------------------------------------

MAIN = "元の仮定"
"""本体の予測を、感度分析と並べるときの名前(論文の図9.1・付録の表の「元の仮定」)。"""

A, B, DIFF = projection.SCENARIO_A, projection.SCENARIO_B, projection.DIFFERENCE

MAIN_VARIABLES = ("real_gdp", "jgb10y", "debt", "strategic_capex")
"""仕様書9章のシミュレーション結果で扱う変数(目的変数3つと中間因子)。図 scenarios・differences に描く。"""

DERIVED: dict[str, tuple[str, str]] = {
    "debt_to_gdp": ("債務残高対GDP比", "%"),
    "interest_fy": ("ネットの利払い費", "兆円"),
    "interest_bonds_fy": ("①a 日銀以外が持つ国債の利息", "兆円"),
    "interest_bills_fy": ("①b 国庫短期証券の利息", "兆円"),
    "interest_reserves_fy": ("② 日銀当座預金への付利", "兆円"),
    "interest_assets_fy": ("③ 政府の金融資産から得る利息", "兆円"),
    "interest_to_gdp_fy": ("ネットの利払い費の名目GDP比", "%"),
    "nominal_gdp_fy": ("名目GDP(年度)", "兆円"),
    "effective_rate_fy": ("実効の金利 r", "%"),
    "nominal_growth_fy": ("名目GDP成長率 g", "%"),
    "rate_minus_growth_fy": ("r − g", "%ポイント"),
    "tax_return_share_fy": ("税収として返ってきた割合", "%"),
    "gap_fy": ("Δ会計", "兆円"),
    "gap_spending_fy": ("上乗せ分の支出の累計", "兆円"),
    "gap_tax_fy": ("税収の増加の累計(差し引く分)", "兆円"),
    "gap_interest_fy": ("利払いの増加の累計", "兆円"),
}
"""内生変数でない指標の名前と単位(6.5節、7.6節)。内生変数の名前と単位は宣言(VariableSpec)から取る。"""

FISCAL_YEAR_TABLES = (
    "interest_fy",
    "interest_to_gdp_fy",
    "nominal_gdp_fy",
    "effective_rate_fy",
    "nominal_growth_fy",
    "rate_minus_growth_fy",
)
"""A・B・B−A を年度ごとに示す指標。ネットの利払い費は額と名目GDP比の両方を示す(6.5.3「示し方」)。"""

INTEREST_PARTS = tuple(f"interest_{p}_fy" for p in projection.INTEREST_PARTS)
"""ネットの利払い費の内訳(①a・①b・②・③)。"""

DECOMPOSITION = ("gap_fy", "gap_spending_fy", "gap_tax_fy", "gap_interest_fy")
"""債務の増え方の内訳(7.6節)。シナリオBだけの値。"""

FIRST_FISCAL_YEAR = 2027
"""年度の値を示す最初の年度。2026年度はシナリオが分かれる前で、2026Q2が実績のため示さない(6.5.3)。"""

SENSITIVITY_POINTS: tuple[tuple[str, str], ...] = (
    ("real_gdp", "2032Q1"),
    ("jgb10y", "2032Q1"),
    ("debt", "2032Q1"),
    ("debt_to_gdp", "2032Q1"),
    ("strategic_capex", "2032Q1"),
    ("interest_fy", "2031"),
    ("interest_to_gdp_fy", "2031"),
    ("rate_minus_growth_fy", "2031"),
    ("tax_return_share_fy", "2031"),
)
"""感度分析で場合を並べる指標と期。四半期の指標は予測の最後の期、年度の指標は最後の年度。"""

TREATMENT_CASES = ("shares_low", "shares_high", "front_loaded")
"""上乗せ分そのものを替えた場合。年度ごとの上乗せ分を本体と並べる。"""

ELASTICITY_PREFIX = "elasticity_"
"""税収弾性値を替えた場合の名前の頭。債務の増え方の内訳を本体と並べる(7.6節)。"""

APPENDIX_CASES = ("var_only_debt",)
"""付録に回す場合(9章)。点と横棒の図で、ほかの場合と分けて示す。"""

BOJ_PLAN: dict[str, str] = {
    "2027Q1": "480兆円程度",
    "2028Q1": "430〜440兆円程度",
    "2029Q1": "390〜400兆円程度",
    "2030Q1": "350〜370兆円程度",
}
"""日本銀行の国債保有残高の見通し(各年3月末。月間2兆円程度の買入れを続けた場合。10.7節の54.)。
比べる相手であってモデルの決まりではないため、core ではなくここに置く。"""

MARKET_DATE = pd.Period("2026-06-30", freq="D")
"""フォワードレートを求める日(予測の起点の期末。7.4.4節の確かめ1.)。"""
SHORT_TENOR, LONG_TENOR = "5年", "15年"
"""フォワードレートに用いる年限(5年後に始まる10年物)。"""

JGB10Y, POLICY_RATE, BOJ_SHARE, DEBT = "jgb10y", "policy_rate", "boj_share", "debt"
REAL_GDP, DEFLATOR = "real_gdp", "gdp_deflator"
TARGETS = ("real_gdp", "jgb10y", "debt")
"""ハイパーパラメータを選ぶのに用いた目的変数(4章の「選ぶ基準」)。"""

HISTORY_START = pd.Period("2016Q1", freq="Q")
"""図 scenarios に描く過去の値の最初の期。予測の帯が見分けられる長さに絞る。"""
VALIDATE_HISTORY = 8
"""validate の図で、起点より前に描く実績の期の数。"""

_COLUMNS_SCENARIO = ("中央値", "5%点", "95%点")
_PROBABILITY = "正である確率(%)"

_PURPOSES = {"score_diff": "点数の差"}
_CASES_SEED = {"no_rerun": "推定し直さなかった場合", "divergence_only": "発散の扱いだけ行った場合"}


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------


def run(
    specs: Sequence[VariableSpec],
    levels: pd.DataFrame,
    validate: ValidateResults,
    elasticity_record: Mapping,
    forecast: ProjectionResults,
    cases: Mapping[str, ProjectionResults],
    case_names: Sequence[str],
    market_rates: pd.DataFrame,
    outputs: Outputs,
    report: Callable[[str], None] = lambda _: None,
) -> None:
    """照合してから、表と図をすべて作る。

    Args:
        specs: 変数の宣言(ダミー変数を除く)。
        levels: levels.csv。図の過去の値と、長短金利差の実績に用いる。
        validate: results/validate/ の結果。
        elasticity_record: tax_elasticity.json。
        forecast: results/forecast/ の結果。addon_annual は data/scenarios/ のもの。
        cases: 場合の名前 → results/sensitivity/<場合>/ の結果。
        case_names: run.toml の設定から決まる場合の名前(sensitivity.case_names)。この順に並べる。
        market_rates: 国債金利情報の日次の値(列に SHORT_TENOR と LONG_TENOR)。
        outputs: 書き出す部品。
        report: 進み具合を知らせる。
    """
    check(validate, forecast, cases, case_names)
    by_name = {spec.name: spec for spec in specs}
    endogenous = [spec for spec in specs if spec.role is Role.ENDOGENOUS]
    labels = _labels(endogenous)

    tables: list[Table] = []
    tables += validate_tables(validate, by_name)
    tables += tax_elasticity_tables(elasticity_record)
    tables += projection_tables("forecast", forecast, endogenous, labels)
    tables += forecast_check_tables(forecast, levels, market_rates)
    tables += scenario_driver_tables(forecast, by_name)
    if forecast.treatment is None:
        raise ValueError("本体の treatment(data/scenarios/treatment.csv)が渡されていない")
    tables.append(treatment_table("forecast/treatment_fy", forecast.treatment, levels, specs))
    ordered = {name: cases[name] for name in case_names}
    for name, result in ordered.items():
        tables += projection_tables(f"sensitivity/{name}", result, endogenous, labels)
    tables += sensitivity_tables(forecast, ordered, endogenous, labels, by_name)
    tables += debt_driver_tables(ordered[DRIVER_CASE], by_name)
    for table in tables:
        outputs.write_table(table)
    report(f"report：表を {len(tables)} 個書いた")

    band_figures = [
        validate_jgb10y_figure(validate, levels, by_name),
        validate_selection_figure(validate, levels, by_name),
        *scenario_figures(forecast, levels, endogenous, labels),
        hypothesis_differences_figure(forecast, labels),
        hypothesis_figure(forecast, levels, labels),
        bounds_figure(forecast),
    ]
    for figure in band_figures:
        outputs.plot_bands(figure)
    for figure in sensitivity_figure(forecast, ordered, endogenous, labels):
        outputs.plot_intervals(figure)
    report(f"report：図を {len(band_figures) + 1} 枚書いた")


def check(
    validate: ValidateResults,
    forecast: ProjectionResults,
    cases: Mapping[str, ProjectionResults],
    case_names: Sequence[str],
) -> None:
    """結果どうしが食い違っていないかを確かめる(このモジュールの説明)。"""
    expected, found = list(case_names), sorted(cases)
    if sorted(expected) != found:
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        raise ReportMismatchError(
            f"感度分析の場合が設定と食い違う(足りない：{missing}、余計：{extra})。sensitivity を回し直すこと。"
        )
    fit = forecast.meta["fit_sha256"]
    stale = [name for name in expected if cases[name].meta["fit_sha256"] != fit]
    if stale:
        raise ReportMismatchError(
            f"感度分析の {stale} が、forecast の記録と違う推定の結果から予測されている。sensitivity を回し直すこと。"
        )
    if forecast.drivers_meta is None:
        raise ReportMismatchError("シナリオの差の要因別分解の表がない。forecast --drivers を実行すること。")
    if forecast.drivers_meta["fit_sha256"] != fit:
        raise ReportMismatchError(
            "シナリオの差の要因別分解の表が、forecast の記録と違う推定の結果から作られている。"
            "forecast --drivers を回し直すこと。"
        )
    used = {k: forecast.meta["hyperparams"][k] for k in HYPERPARAM_COLUMNS}
    selected = {k: validate.selected[k] for k in HYPERPARAM_COLUMNS}
    if used != selected:
        raise ReportMismatchError(
            f"forecast のハイパーパラメータ {used} が validate で選んだもの {selected} と違う。forecast を回し直すこと。"
        )


def _labels(endogenous: Sequence[VariableSpec]) -> dict[str, tuple[str, str]]:
    """指標の名前 → (日本語の名前, 単位)。"""
    out = {spec.name: (spec.label, spec.unit) for spec in endogenous}
    out.update(DERIVED)
    return out


# ---------------------------------------------------------------------------
# validate の表
# ---------------------------------------------------------------------------


def validate_tables(v: ValidateResults, specs: Mapping[str, VariableSpec]) -> list[Table]:
    out = [accuracy_table(v.test_summary, specs), selection_table(v.selection, specs), convergence_table(v)]
    out += seed_tables(v.check)
    out.append(jgb10y_bias_table(v))
    out += driver_tables(v, specs)
    return out


def accuracy_table(summary: pd.DataFrame, specs: Mapping[str, VariableSpec]) -> Table:
    """テスト期間の精度(4章の5.)。9つの内生変数 × 期先の区切り。"""
    order = {name: k for k, name in enumerate(specs)}
    rows = summary.assign(_order=summary["variable"].map(order)).sort_values("_order", kind="stable")
    table = pd.DataFrame(
        {
            "変数": [specs[v].label for v in rows["variable"]],
            "期先": rows["horizons"].astype(str).to_numpy(),
            "数": rows["n"].astype(int).to_numpy(),
            "相対CRPS": rows["relative_crps"].to_numpy(),
            "相対RMSE": rows["relative_rmse"].to_numpy(),
            "90%区間に入った割合(%)": (rows["coverage_90"] * 100).to_numpy(),
        }
    )
    return Table("validate/accuracy", table, {"相対CRPS": 3, "相対RMSE": 3, "90%区間に入った割合(%)": 1})


def selection_table(selection: pd.DataFrame, specs: Mapping[str, VariableSpec]) -> Table:
    """選定期間の候補ごとの点数(4章の「選ぶ基準」)。目的変数3つの相対CRPS と、その平均の点数。"""
    table = pd.DataFrame(
        {
            "段階": selection["stage"].to_numpy(),
            "p": selection["p"].astype(int).to_numpy(),
            "q_g": selection["q_g"].astype(int).to_numpy(),
            "λ": selection["lam"].astype(float).to_numpy(),
            "θ": selection["theta"].astype(float).to_numpy(),
            **{specs[t].label: selection[t].to_numpy() for t in TARGETS},
            "点数": selection["score"].to_numpy(),
            "選んだ": np.where(selection["chosen"].astype(bool), "○", ""),
        }
    )
    decimals = {"λ": 2, "θ": 2, "点数": 4, **{specs[t].label: 4 for t in TARGETS}}
    return Table("validate/selection", table, decimals)


def convergence_table(v: ValidateResults) -> Table:
    """MCMC の収束の指標(7.4.2節)。validate の選定期間・テスト期間。

    列は2つ(選定期間・テスト期間)しかないので、項目を縦に並べる(横に並べると論文の幅に収まらない)。
    """
    columns: dict[str, list[float]] = {}
    for kind, label in ((SELECTION, "選定期間"), (TEST, "テスト期間")):
        d = v.diagnostics[v.diagnostics["period_kind"] == kind]
        rejected = v.rejected_diagnostics[v.rejected_diagnostics["period_kind"] == kind]
        columns[label] = [
            len(d),
            len(rejected),
            d["max_rhat"].max(),
            d["min_ess_bulk"].min(),
            d["min_ess_tail"].min(),
            int(d["divergences"].sum()),
            d["max_depth_share"].max() * 100,
        ]
    items = [
        ("推定の回数", 0),
        ("推定し直した回数", 0),
        ("R-hat の最大値", 4),
        ("bulk-ESS の最小値", 0),
        ("tail-ESS の最小値", 0),
        ("発散の数", 0),
        ("歩数の上限に達した割合の最大値(%)", 2),
    ]
    table = pd.DataFrame({"項目": [i for i, _ in items], **{k: [float(x) for x in v_] for k, v_ in columns.items()}})
    digits = [d for _, d in items]
    return Table("validate/convergence", table, dict.fromkeys(columns, digits))


def forecast_convergence_table(name: str, meta: Mapping) -> Table:
    """本番の推定の収束の指標。試した設定(回)ごとに列を作り、項目を縦に並べる。"""
    items = [
        ("target_accept", "target_accept", 2),
        ("ウォームアップ", "tune", 0),
        ("取り出す組", "draws", 0),
        ("R-hat の最大値", "max_rhat", 4),
        ("bulk-ESS の最小値", "min_ess_bulk", 0),
        ("tail-ESS の最小値", "min_ess_tail", 0),
        ("発散の数", "divergences", 0),
        ("歩数の上限に達した割合(%)", "max_depth_share", 2),
    ]
    scale = {"max_depth_share": 100}
    columns = {
        f"{k + 1}回目": [float(a[key]) * scale.get(key, 1) for _, key, _ in items]
        for k, a in enumerate(meta["attempts"])
    }
    table = pd.DataFrame({"項目": [label for label, _, _ in items], **columns})
    met = {"項目": "目安を満たしたか", **{c: ("はい" if a["converged"] else "いいえ") for c, a in zip(columns, meta["attempts"], strict=True)}}
    table = pd.concat([table, pd.DataFrame([met])], ignore_index=True)
    digits = [d for _, _, d in items] + [0]
    return Table(name, table, dict.fromkeys(columns, digits))


def _candidate(record: Mapping) -> str:
    return f"p={record['p']}, q_g={record['q_g']}, λ={record['lam']:g}, θ={record['theta']:g}"


def _purpose(text: str) -> str:
    if text.startswith("rank:"):
        return f"{text.removeprefix('rank:')}の順位"
    return _PURPOSES.get(text, text)


def seed_tables(check: Mapping) -> list[Table]:
    """種によるぶれの確かめ(7.4.3節)。判断は validate --seed-spread が済ませており、ここでは表にするだけ。"""
    seeds = [int(s) for s in check["seeds"]]
    scores = pd.DataFrame(
        [
            {
                "候補": _candidate(c),
                "測った目的": "・".join(_purpose(p) for p in c["purposes"]),
                "何回目": int(c["round"]),
                **{f"種{s}": c["scores"][str(s)] for s in seeds},
                "幅": c["width"],
            }
            for c in check["candidates"]
        ]
    )
    score_decimals = {**{f"種{s}": 4 for s in seeds}, "幅": 4}

    def diff_rows(records: Sequence[Mapping], seed_of: Callable[[Mapping], int], judged: bool) -> pd.DataFrame:
        columns = ["種", "場合", "候補", "推定し直す前", "推定し直した後", "差", "幅"]
        rows = []
        for r in records:
            row = {
                "種": seed_of(r),
                "場合": _CASES_SEED.get(r["case"], r["case"]),
                "候補": _candidate(r),
                "推定し直す前": r["before"],
                "推定し直した後": r["after"],
                "差": r["difference"],
                "幅": r["width"],
            }
            if judged:
                row["幅に収まるか"] = "はい" if r["ok"] else "いいえ"
            rows.append(row)
        return pd.DataFrame(rows, columns=columns + (["幅に収まるか"] if judged else []))

    diff_decimals = {"推定し直す前": 4, "推定し直した後": 4, "差": 4, "幅": 4}
    selection = pd.DataFrame(
        [
            {
                "場合": _CASES_SEED.get(r["case"], r["case"]),
                "段階": r["stage"],
                "もとの選択": _candidate(r["original"]),
                "推定し直す前の結果での選択": _candidate(r["before"]),
                "同じか": "はい" if r["ok"] else "いいえ",
            }
            for r in check["selection"]
        ]
    )
    draws = pd.DataFrame(
        [
            {
                "段階": r["stage"],
                "種": int(r["seed"]),
                "1位の候補": _candidate(r["best"]),
                "もとの種と同じか": "はい" if r["ok"] else "いいえ",
            }
            for r in check["draws"]
        ]
    )
    thresholds = pd.DataFrame(
        {"段階": list(check["thresholds"]), "測り足しの基準": [float(x) for x in check["thresholds"].values()]}
    )
    only_best = check["score_diff_only_best"]
    summary = pd.DataFrame(
        {
            "項目": [
                "確かめた場合",
                "確かめなかった場合",
                "点数の差によって測り足した候補が1位になった種",
                "推定のやり直しが要るか",
            ],
            "内容": [
                "・".join(_CASES_SEED.get(c["case"], c["case"]) for c in check["cases"] if c["checked"]) or "なし",
                "・".join(_CASES_SEED.get(c["case"], c["case"]) for c in check["cases"] if not c["checked"]) or "なし",
                "・".join(str(x) for x in only_best) if only_best else "なし",
                "はい" if check["redo"] else "いいえ",
            ],
        }
    )
    original_seed = seeds[0]
    return [
        Table("validate/seed_scores", scores, score_decimals),
        Table("validate/seed_score_diff", diff_rows(check["score_diff"], lambda r: original_seed, judged=True), diff_decimals),
        Table("validate/seed_reruns", diff_rows(check["seed_reruns"], lambda r: int(r["seed"]), judged=False), diff_decimals),
        Table("validate/seed_selection", selection, {}),
        Table("validate/seed_draws", draws, {}),
        Table("validate/seed_thresholds", thresholds, {"測り足しの基準": 4}),
        Table("validate/seed_summary", summary, {}),
    ]


def _selected_rows(table: pd.DataFrame, selected: Mapping[str, float]) -> pd.Series:
    mask = pd.Series(True, index=table.index)
    for k in HYPERPARAM_COLUMNS:
        mask &= np.isclose(table[k].astype(float), float(selected[k]))
    return mask


def jgb10y_bias_table(v: ValidateResults) -> Table:
    """テスト期間の、10年物国債の金利の予測の中央値 − 実績(7.4.4節の確かめ3.)。"""
    s = v.scores
    rows = s[
        (s["period_kind"] == TEST) & (s["method"] == BVAR) & (s["variable"] == JGB10Y) & _selected_rows(s, v.selected)
    ].sort_values(["origin", "horizon"])
    table = pd.DataFrame(
        {
            "起点": rows["origin"].astype(str).to_numpy(),
            "期先": rows["horizon"].astype(int).to_numpy(),
            "中央値 − 実績(%ポイント)": rows["error"].to_numpy(),
        }
    )
    return Table("validate/jgb10y_bias", table, {"中央値 − 実績(%ポイント)": 2})


# ---------------------------------------------------------------------------
# 外れの要因の確かめの表(4章の5.)
# ---------------------------------------------------------------------------

DRIVER_TARGETS = (REAL_GDP, DEBT)
"""要因を分けて示す変数。テスト期間で相対CRPSが1を上回った目的変数(4章の5.)。"""

DRIVER_COEFFICIENT_FACTORS = (
    FACTOR_OWN_LAGS,
    factor_name(FACTOR_EXOGENOUS, "foreign_gdp"),
    factor_name(FACTOR_TREATMENT, "industry_spending"),
    factor_name(FACTOR_TREATMENT, "public_investment"),
)
"""係数の表に載せる要因(4章の5.「結果」で述べるもの)。"""

_FACTOR_TOTAL, _FACTOR_ACTUAL = "予測の変化(合計)", "実績の変化"


def _factor_label(factor: str, specs: Mapping[str, VariableSpec]) -> str:
    """要因の名前(ports.FACTOR_*)の日本語の書き方。"""
    fixed = {
        FACTOR_CONSTANT: "定数項",
        FACTOR_OWN_LAGS: "自分のラグ",
        FACTOR_DUMMIES: "ダミー変数",
        FACTOR_STEP_HOOK: "置き換えと切り詰め",
    }
    if factor in fixed:
        return fixed[factor]
    kind, _, variable = factor.partition(":")
    prefix = {FACTOR_LAGS: "ほかの変数のラグ", FACTOR_TREATMENT: "処置変数", FACTOR_EXOGENOUS: "外生変数"}[kind]
    return f"{prefix}：{specs[variable].label}"


def _origins(v: ValidateResults) -> list[str]:
    return sorted(v.driver_paths["origin"].astype(str).unique())


def driver_tables(v: ValidateResults, specs: Mapping[str, VariableSpec]) -> list[Table]:
    out = [driver_drift_table(v, specs)]
    out += [drivers_table(v, specs, name) for name in DRIVER_TARGETS]
    out.append(drivers_lags_table(v, specs))
    out.append(driver_coefficients_table(v, specs))
    return out


def driver_drift_table(v: ValidateResults, specs: Mapping[str, VariableSpec]) -> Table:
    """起点ごとの、1期あたりの平均の変化(予測と実績)。予測は将来の誤差を0にした経路。"""
    paths = v.driver_paths.assign(origin=lambda t: t["origin"].astype(str))
    rows = []
    for origin in _origins(v):
        block = paths[paths["origin"] == origin]
        horizon = block["period"].nunique()
        row = {"起点": origin, "期数": horizon}
        for name in DRIVER_TARGETS:
            last = block[block["variable"] == name].sort_values("period").iloc[-1]
            label = specs[name].label
            row[f"{label} 予測"] = (last["path"] - last["start"]) / horizon
            row[f"{label} 実績"] = (last["actual"] - last["start"]) / horizon
        rows.append(row)
    table = pd.DataFrame(rows)
    groups = {
        f"{specs[n].label} {kind}": (specs[n].label, kind) for n in DRIVER_TARGETS for kind in ("予測", "実績")
    }
    return Table(
        "validate/driver_drift", table, {c: 2 for c in groups}, groups=groups
    )


def _cumulative(v: ValidateResults, name: str) -> pd.DataFrame:
    """起点ごとの、予測の終点までの要因ごとの寄与の合計(行が要因、列が起点)。要因の並びは drivers.csv の順。"""
    rows = v.drivers.assign(origin=lambda t: t["origin"].astype(str))
    rows = rows[rows["variable"] == name]
    order = list(dict.fromkeys(rows["factor"]))
    return rows.pivot_table(index="factor", columns="origin", values="contribution", aggfunc="sum").loc[order]


def _changes(v: ValidateResults, name: str) -> tuple[pd.Series, pd.Series]:
    """起点ごとの、予測(誤差を0にした経路)と実績の、起点から予測の終点までの変化。"""
    paths = v.driver_paths.assign(origin=lambda t: t["origin"].astype(str))
    last = paths[paths["variable"] == name].sort_values("period").groupby("origin").last()
    return last["path"] - last["start"], last["actual"] - last["start"]


def drivers_table(v: ValidateResults, specs: Mapping[str, VariableSpec], name: str) -> Table:
    """1つの変数の、予測の終点までの要因ごとの寄与(行が要因、列が起点)。ほかの変数のラグは合計の1行にまとめる。"""
    cumulative = _cumulative(v, name)
    lags = [f for f in cumulative.index if f.startswith(f"{FACTOR_LAGS}:")]
    merged = cumulative.drop(index=lags)
    position = list(merged.index).index(FACTOR_OWN_LAGS) + 1
    labels = [_factor_label(f, specs) for f in merged.index]
    values = list(merged.to_numpy())
    labels.insert(position, "ほかの変数のラグ(合計)")
    values.insert(position, cumulative.loc[lags].sum().to_numpy())
    predicted, actual = _changes(v, name)
    origins = list(cumulative.columns)
    labels += [_FACTOR_TOTAL, _FACTOR_ACTUAL]
    values += [predicted[origins].to_numpy(), actual[origins].to_numpy()]
    table = pd.DataFrame(values, columns=origins)
    table.insert(0, "要因", labels)
    return Table(f"validate/drivers_{name}", table, {o: 2 for o in origins})


def drivers_lags_table(v: ValidateResults, specs: Mapping[str, VariableSpec]) -> Table:
    """ほかの変数のラグの寄与の、変数ごとの内訳(drivers_<変数> の合計の1行を分けたもの)。"""
    frames = []
    for name in DRIVER_TARGETS:
        cumulative = _cumulative(v, name)
        lags = cumulative.loc[
            [f for f in cumulative.index if f.startswith(f"{FACTOR_LAGS}:") and f != factor_name(FACTOR_LAGS, name)]
        ]
        frame = lags.reset_index(drop=True)
        frame.insert(0, "ラグの変数", [specs[f.partition(":")[2]].label for f in lags.index])
        frame.insert(0, "変数", specs[name].label)
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    return Table("validate/drivers_lags", table, {o: 2 for o in _origins(v)})


def driver_coefficients_table(v: ValidateResults, specs: Mapping[str, VariableSpec]) -> Table:
    """起点ごとの主な係数(ラグについての和)の平均と90%区間。式・係数・起点を縦に並べる(横に並べると論文の幅に収まらないため)。"""
    rows = v.driver_coefficients.assign(origin=lambda t: t["origin"].astype(str))
    records = []
    for name in DRIVER_TARGETS:
        for factor in DRIVER_COEFFICIENT_FACTORS:
            for origin in _origins(v):
                cell = rows[(rows["equation"] == name) & (rows["factor"] == factor) & (rows["origin"] == origin)]
                if len(cell) != 1:
                    raise ValueError(f"driver_coefficients.csv に {name}・{factor}・{origin} の行が1つない")
                c = cell.iloc[0]
                records.append(
                    {"式": specs[name].label, "係数": _factor_label(factor, specs), "起点": origin,
                     "平均": c["mean"], "5%点": c["q05"], "95%点": c["q95"]}
                )
    return Table("validate/driver_coefficients", pd.DataFrame(records), {"平均": 3, "5%点": 3, "95%点": 3})


# ---------------------------------------------------------------------------
# 税収弾性値の表(7.6節)
# ---------------------------------------------------------------------------


def _regressor(name: str) -> str:
    if name == "const":
        return "定数項"
    if name == "e0":
        return "e0(当年度の名目GDPの伸び)"
    if name == "e1":
        return "e1(前年度の名目GDPの伸び)"
    if name.startswith("tax_hike_"):
        return f"消費税率の引き上げ({name.removeprefix('tax_hike_')}年度)"
    return name


def tax_elasticity_tables(record: Mapping) -> list[Table]:
    coefficients = pd.DataFrame(
        [
            {"説明変数": _regressor(name), "係数": c["coef"], "標準誤差": c["se"], "t 値": c["t"], "p 値": c["p"]}
            for name, c in record["coefficients"].items()
        ]
    )
    checks = record["checks"]
    # 推定期間は1つだけなので、項目を縦に並べる(横に並べると列が多く、論文の幅に収まらない)
    period = f"{record['first_year']}〜{record['last_year']}年度"
    summary_rows = [
        ("e(e0 + e1)", record["e"], 4),
        ("e の標準誤差", record["se_e"], 4),
        (f"e の{record['interval'] * 100:.0f}%信頼区間の下端", record["e_low"], 4),
        (f"e の{record['interval'] * 100:.0f}%信頼区間の上端", record["e_high"], 4),
        ("e0 と e1 の推定値の相関", checks["corr_e0_e1"], 3),
        ("観測数", record["nobs"], 0),
        ("残差の自由度", record["df_resid"], 0),
        ("決定係数", record["r_squared"], 3),
        ("Durbin–Watson 統計量", checks["autocorrelation"]["durbin_watson"], 4),
        (f"税収対GDP比({record['tax_to_gdp_year']}年度)", record["tax_to_gdp"], 4),
    ]
    summary = pd.DataFrame(
        {"項目": [label for label, _, _ in summary_rows], period: [float(v) for _, v, _ in summary_rows]}
    )
    summary_digits = [d for _, _, d in summary_rows]
    tests = pd.DataFrame(
        [
            {"帰無仮説": "e = 0", "t 値": checks["test_e"]["zero"]["t"], "p 値": checks["test_e"]["zero"]["p"]},
            {"帰無仮説": "e = 1", "t 値": checks["test_e"]["one"]["t"], "p 値": checks["test_e"]["one"]["p"]},
        ]
    )
    leave = pd.DataFrame(
        [
            {
                "除いた年度": int(year),
                "観測数": int(r["nobs"]),
                "e0": r["e0"]["coef"],
                "e0 の標準誤差": r["e0"]["se"],
                "e1": r["e1"]["coef"],
                "e1 の標準誤差": r["e1"]["se"],
            }
            for year, r in checks["leave_one_out"].items()
        ]
    )

    def estimate(label: str, period: str, r: Mapping) -> dict:
        return {
            "推定": label,
            "期間": period,
            "観測数": int(r["nobs"]),
            "e0": r["e0"]["coef"],
            "e0 の標準誤差": r["e0"]["se"],
            "e1": r["e1"]["coef"],
            "e1 の標準誤差": r["e1"]["se"],
        }

    full = f"{record['first_year']}〜{record['last_year']}年度"
    main = {"nobs": record["nobs"], **{k: record["coefficients"][k] for k in ("e0", "e1")}}
    robust = [estimate("本番", full, main)]
    robust += [
        estimate("・".join(f"{y}" for y in r["years"]) + "年度を除く", full, r) for r in checks["excluded"]
    ]
    robust += [
        estimate(label, f"{r['first_year']}〜{r['last_year']}年度", r)
        for label, r in zip(("前半", "後半"), checks["halves"], strict=True)
    ]
    without = checks["without_e1"]
    without_e1 = pd.DataFrame(
        [
            {
                "e0": without["e0"]["coef"],
                "e0 の標準誤差": without["e0"]["se"],
                "観測数": int(without["nobs"]),
                "感度分析の幅の下端": record["e_low"],
                "感度分析の幅の上端": record["e_high"],
                "幅に入るか": "はい" if record["e_low"] <= without["e0"]["coef"] <= record["e_high"] else "いいえ",
            }
        ]
    )
    auto = checks["autocorrelation"]
    autocorrelation = pd.DataFrame(
        [
            {"検定": "Breusch–Godfrey", "ラグ": int(bg["lags"]), "LM 統計量": bg["lm"], "p 値": bg["p"]}
            for bg in auto["breusch_godfrey"]
        ]
    )
    four = {"係数": 4, "標準誤差": 4, "t 値": 3, "p 値": 4}
    est = {"e0": 4, "e0 の標準誤差": 4, "e1": 4, "e1 の標準誤差": 4}
    return [
        Table("tax_elasticity/coefficients", coefficients, four),
        Table("tax_elasticity/summary", summary, {period: summary_digits}),
        Table("tax_elasticity/test_e", tests, {"t 値": 3, "p 値": 4}),
        Table("tax_elasticity/leave_one_out", leave, est),
        Table("tax_elasticity/robustness", pd.DataFrame(robust), est),
        Table(
            "tax_elasticity/without_e1",
            without_e1,
            {"e0": 4, "e0 の標準誤差": 4, "感度分析の幅の下端": 4, "感度分析の幅の上端": 4},
        ),
        Table("tax_elasticity/autocorrelation", autocorrelation, {"LM 統計量": 4, "p 値": 4}),
    ]


# ---------------------------------------------------------------------------
# 予測の表(forecast と、感度分析の場合ごと)
# ---------------------------------------------------------------------------


def _rows(summary: pd.DataFrame, indicator: str, scenario: str) -> pd.DataFrame:
    rows = summary[(summary["indicator"] == indicator) & (summary["scenario"] == scenario)]
    if rows.empty:
        raise ValueError(f"summary.csv に {indicator} の {scenario} の行がない")
    return rows.set_index("period")


B_ONLY = (*DECOMPOSITION, "tax_return_share_fy")
"""シナリオBの値だけを持つ指標(summary.csv に A と B − A の行がない)。"""


def _periods(summary: pd.DataFrame, indicator: str, fiscal: bool) -> list[str]:
    """summary.csv にある指標の期。年度の指標は FIRST_FISCAL_YEAR からにする。"""
    periods = list(_rows(summary, indicator, B if indicator in B_ONLY else DIFF).index)
    return [p for p in periods if int(p) >= FIRST_FISCAL_YEAR] if fiscal else periods


def _scenario_columns(summary: pd.DataFrame, indicator: str, periods: Sequence[str]) -> dict[str, np.ndarray]:
    columns: dict[str, np.ndarray] = {}
    for scenario in (A, B, DIFF):
        rows = _rows(summary, indicator, scenario).loc[list(periods)]
        for label, q in zip(_COLUMNS_SCENARIO, ("q50", "q05", "q95")):
            columns[f"{scenario} {label}"] = rows[q].to_numpy()
    columns[_PROBABILITY] = _rows(summary, indicator, DIFF).loc[list(periods), "p_positive"].to_numpy() * 100
    return columns


def _b_columns(summary: pd.DataFrame, indicator: str, periods: Sequence[str]) -> dict[str, np.ndarray]:
    rows = _rows(summary, indicator, B).loc[list(periods)]
    return {label: rows[q].to_numpy() for label, q in zip(_COLUMNS_SCENARIO, ("q50", "q05", "q95"))}


def _diff_columns(summary: pd.DataFrame, indicator: str, periods: Sequence[str]) -> dict[str, np.ndarray]:
    rows = _rows(summary, indicator, DIFF).loc[list(periods)]
    out = {f"{DIFF} {label}": rows[q].to_numpy() for label, q in zip(_COLUMNS_SCENARIO, ("q50", "q05", "q95"))}
    out[_PROBABILITY] = rows["p_positive"].to_numpy() * 100
    return out


def _decimals(columns: Sequence[str], digits: int) -> dict[str, int]:
    return {c: (1 if c == _PROBABILITY else digits) for c in columns}


DIGITS = 2
"""予測の表の小数の桁数。"""


def _period_label(period: str) -> str:
    return f"{period}年度" if period.isdigit() else period


def scenario_table(name: str, summary: pd.DataFrame, indicator: str, fiscal: bool) -> Table:
    """期ごとの A・B・B−A の中央値と90%区間、差が正である確率(7.5節の4.)。"""
    periods = _periods(summary, indicator, fiscal)
    columns = _scenario_columns(summary, indicator, periods)
    table = pd.DataFrame({"期": [_period_label(p) for p in periods], **columns})
    return Table(name, table, _decimals(list(columns), DIGITS), groups=_scenario_groups(list(columns)))


_SCENARIO_GROUP_LABELS = {A: "シナリオA", B: "シナリオB", DIFF: f"差({DIFF})"}


def _scenario_groups(columns: Sequence[str]) -> dict[str, tuple[str, str]]:
    """見出しを2段にする。上の段はシナリオ(A・B・B−A)、下の段は中央値・5%点・95%点。

    「A 中央値」のような名前を1段に並べると、11列の表が本文の幅を超えるため。
    「正である確率(%)」は1列だけを2段に折る。
    """
    groups: dict[str, tuple[str, str]] = {}
    for column in columns:
        scenario, _, label = column.partition(" ")
        if scenario in _SCENARIO_GROUP_LABELS and label in _COLUMNS_SCENARIO:
            groups[column] = (_SCENARIO_GROUP_LABELS[scenario], label)
    groups[_PROBABILITY] = ("正である", "確率(%)")
    return groups


def pct_table(name: str, summary: pd.DataFrame, variable: str) -> Table:
    """自然対数の100倍の変数の差を「何%違うか」(B ÷ A − 1 の100倍)で示す。"""
    indicator = f"{variable}_pct"
    periods = _periods(summary, indicator, False)
    columns = _diff_columns(summary, indicator, periods)
    table = pd.DataFrame({"期": periods, **columns})
    return Table(name, table, _decimals(list(columns), DIGITS))


def diff_table(name: str, summary: pd.DataFrame, variable: str) -> Table:
    """水準のまま入れた変数(%で表す率)の差を、%ポイント(B − A)だけで示す。

    値は scenario_table の差(B−A)の列と同じ。差だけを見る表を、自然対数の100倍の変数の *_pct と並べて
    置けるようにするため。
    """
    periods = _periods(summary, variable, False)
    columns = _diff_columns(summary, variable, periods)
    table = pd.DataFrame({"期": periods, **columns})
    return Table(name, table, _decimals(list(columns), DIGITS))


def projection_tables(
    prefix: str,
    result: ProjectionResults,
    endogenous: Sequence[VariableSpec],
    labels: Mapping[str, tuple[str, str]],
) -> list[Table]:
    """1つの予測(本体か感度分析の1つの場合)の表。"""
    s = result.summary
    out: list[Table] = []
    for spec in endogenous:
        out.append(scenario_table(f"{prefix}/{spec.name}", s, spec.name, fiscal=False))
        if spec.form is Form.LOG100:
            out.append(pct_table(f"{prefix}/{spec.name}_pct", s, spec.name))
        elif spec.form is Form.LEVEL:
            out.append(diff_table(f"{prefix}/{spec.name}_diff", s, spec.name))
    out.append(scenario_table(f"{prefix}/debt_to_gdp", s, "debt_to_gdp", fiscal=False))
    for indicator in FISCAL_YEAR_TABLES:
        out.append(scenario_table(f"{prefix}/{indicator}", s, indicator, fiscal=True))

    parts = []
    for indicator in INTEREST_PARTS:
        periods = _periods(s, indicator, True)
        parts.append(
            pd.DataFrame(
                {
                    # 「内訳：年度」の形にし、LaTeX では内訳を区分の見出しの行にする(内訳の列を毎行書くと幅を超えるため)
                    "年度": [f"{labels[indicator][0]}：{_period_label(p)}" for p in periods],
                    **_scenario_columns(s, indicator, periods),
                }
            )
        )
    parts_table = pd.concat(parts, ignore_index=True)
    value_columns = list(parts_table.columns[1:])
    out.append(
        Table(
            f"{prefix}/interest_parts",
            parts_table,
            _decimals(value_columns, DIGITS),
            groups=_scenario_groups(value_columns),
            row_groups="年度",
        )
    )

    periods = _periods(s, "tax_return_share_fy", True)
    columns = _b_columns(s, "tax_return_share_fy", periods)
    out.append(
        Table(
            f"{prefix}/tax_return_share_fy",
            pd.DataFrame({"年度": [_period_label(p) for p in periods], **columns}),
            _decimals(list(columns), DIGITS),
        )
    )
    out.append(decomposition_table(f"{prefix}/decomposition", s, labels))
    out.append(bounds_table(f"{prefix}/bounds", result.bounds))
    out.append(fixed_values_table(f"{prefix}/fixed_values", result.meta))
    if "attempts" in result.meta:  # 推定した forecast だけが持つ
        out.append(forecast_convergence_table(f"{prefix}/convergence", result.meta))
    return out


def decomposition_table(name: str, summary: pd.DataFrame, labels: Mapping[str, tuple[str, str]]) -> Table:
    """債務の増え方の内訳の、2027〜2031年度の各年度末の値(7.6節)。シナリオBの値。"""
    parts = []
    for indicator in DECOMPOSITION:
        periods = _periods(summary, indicator, True)
        parts.append(
            pd.DataFrame(
                {
                    "内訳": labels[indicator][0],
                    "年度末": [_period_label(p) for p in periods],
                    **_b_columns(summary, indicator, periods),
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)
    return Table(name, table, _decimals(list(table.columns[2:]), DIGITS))


def bounds_table(name: str, bounds: pd.DataFrame) -> Table:
    """範囲の端に当たった組の割合の、シナリオごとの最大値と、それが起きた期(7.4.4節)。"""
    rows = []
    for scenario, group in bounds.groupby("scenario", sort=True):
        g = group.reset_index(drop=True)
        share, policy = g["boj_share_at_bound"], g["policy_rate_below_min"]
        rows.append(
            {
                "シナリオ": scenario,
                "日銀保有割合が端に当たった組の割合の最大値(%)": share.max() * 100,
                "最大となった期(日銀保有割合)": str(g.loc[share.idxmax(), "period"]),
                "政策金利が最小値を下回った組の割合の最大値(%)": policy.max() * 100,
                "最大となった期(政策金利)": str(g.loc[policy.idxmax(), "period"]),
            }
        )
    return Table(
        name,
        pd.DataFrame(rows),
        {"日銀保有割合が端に当たった組の割合の最大値(%)": 2, "政策金利が最小値を下回った組の割合の最大値(%)": 2},
    )


FIXED_VALUES: dict[str, tuple[str, str]] = {
    "average_rate": ("平均利率の出発点(2026Q2)", "%"),
    "refinancing_share": ("1年間に借り換える割合 φ", "比"),
    "current_account_ratio": ("当座預金 ÷ 日銀の国債の保有額 k", "比"),
    "bills": ("日銀以外が持つ国庫短期証券 S", "兆円"),
    "fiscal_loans": ("財政投融資の貸付金 L", "兆円"),
    "fx_reserves": ("外貨準備(円建て)", "兆円"),
    "exchange_rate": ("名目実効為替レート(2026Q2)", "指数"),
    "fx_yield": ("外貨準備の利回り(2025年度)", "%"),
    "holdings_floor": ("日銀が少なくとも持つ国債の額 m × N", "兆円"),
}
"""2026Q2時点で固定した値(6.5.3「用いるデータ」、7.4.4節「下限」)の名前と単位。"""

ELASTICITY_VALUES: dict[str, tuple[str, str]] = {
    "e0": ("税収弾性値 e0", "比"),
    "e1": ("税収弾性値 e1", "比"),
    "tax_to_gdp": ("税収対GDP比", "比"),
}
"""用いた税収弾性値の名前と単位。"""


def fixed_values_table(name: str, meta: Mapping) -> Table:
    rows = [
        {"項目": label, "値": float(meta["interest_base"][key]), "単位": unit}
        for key, (label, unit) in FIXED_VALUES.items()
    ]
    rows += [
        {"項目": label, "値": float(meta["elasticity"][key]), "単位": unit}
        for key, (label, unit) in ELASTICITY_VALUES.items()
    ]
    return Table(name, pd.DataFrame(rows), {"値": 4})


# ---------------------------------------------------------------------------
# 両シナリオの処置変数の年度の値(5章)
# ---------------------------------------------------------------------------


def treatment_table(
    name: str, treatment: pd.DataFrame, levels: pd.DataFrame, specs: Sequence[VariableSpec]
) -> Table:
    """両シナリオの処置変数の年度の値(兆円)を、変数ごとに「Aの延長分・上乗せ分・Bの合計・B÷A」で並べる。

    年度の値は、その年度の4つの四半期(Q2〜翌年Q1)の値の和とする。予測期間の最初の年度(2026年度)は、
    実績の四半期(2026Q2、levels.csv)と予測期間の四半期(treatment.csv)を合わせて4つになる。
    実績の四半期の上乗せ分は0とする。

    Args:
        name: 表の名前。
        treatment: treatment.csv の中身。行は (quarter, variable)、列は extension と addon。
        levels: levels.csv。最初の年度の実績の四半期に用いる。
        specs: 変数の宣言。役割が処置変数のものを、この順に並べる。
    """
    years = fiscal_years(FORECAST)
    known = FULL_SAMPLE[fiscal_years(FULL_SAMPLE) == years[0]]
    columns: dict[str, np.ndarray] = {}
    groups: dict[str, tuple[str, str]] = {}
    for spec in (s for s in specs if s.role is Role.TREATMENT):
        values = treatment.xs(spec.name, level="variable")
        if not values.index.equals(FORECAST):
            raise ValueError(f"treatment.csv の {spec.name} の期が予測期間({FORECAST[0]}〜{FORECAST[-1]})と食い違う")
        past = levels.loc[known, spec.name]
        extension = pd.concat([past, values["extension"]])
        addon = pd.concat([pd.Series(0.0, index=known), values["addon"]])
        counts = extension.groupby(fiscal_years(extension.index)).size()
        if (counts != 4).any():
            raise ValueError(f"{spec.name} の年度に、四半期が4つそろわない年度がある：{counts[counts != 4].to_dict()}")
        a = extension.groupby(fiscal_years(extension.index)).sum()
        up = addon.groupby(fiscal_years(addon.index)).sum()
        values_by_part = {
            "シナリオAの延長分": a,
            "上乗せ分": up,
            "シナリオBの合計": a + up,
            "B÷A(倍)": (a + up) / a,
        }
        for part, value in values_by_part.items():
            column = f"{spec.label} {part}"
            columns[column] = value.to_numpy()
            groups[column] = (spec.label, TREATMENT_PARTS_SHORT[part])
    table = pd.DataFrame({"年度": [f"{y}年度" for y in years.unique()], **columns})
    return Table(name, table, {c: DIGITS for c in columns}, groups=groups)


TREATMENT_PARTS_SHORT = {
    "シナリオAの延長分": "A(延長分)",
    "上乗せ分": "上乗せ分",
    "シナリオBの合計": "B(合計)",
    "B÷A(倍)": "B÷A(倍)",
}
"""処置変数の年度の表の、2段の見出しの下の段の短い書き方。"""


# ---------------------------------------------------------------------------
# forecast だけの確かめの表(7.4.4節)
# ---------------------------------------------------------------------------


def _draw_quantiles(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(組, 期) の配列の、期ごとの中央値・5%点・95%点。"""
    q05, q50, q95 = np.quantile(values, projection.QUANTILES, axis=0)
    return q50, q05, q95


def forecast_check_tables(forecast: ProjectionResults, levels: pd.DataFrame, market: pd.DataFrame) -> list[Table]:
    if forecast.paths is None:
        raise ValueError("forecast の paths.nc が渡されていない")
    return [boj_holdings_table(forecast), *jgb10y_check_tables(forecast, levels, market)]


def boj_holdings_table(forecast: ProjectionResults) -> Table:
    """日銀の国債保有残高の見通しと、VARの日銀の保有額(日銀保有割合 × 債務残高)の比較(7.4.4節)。

    日銀の保有額は、組ごとに掛けてから分位点をとる(中央値どうしを掛けない)。
    """
    level = forecast.paths["level"]
    periods = list(BOJ_PLAN)
    columns: dict[str, np.ndarray] = {}
    for scenario in (A, B):
        share = level.sel(scenario=scenario, variable=BOJ_SHARE, period=periods).to_numpy()
        debt = level.sel(scenario=scenario, variable=DEBT, period=periods).to_numpy()
        for label, values in zip(_COLUMNS_SCENARIO, _draw_quantiles(share / 100 * debt)):
            columns[f"{scenario} {label}"] = values
    table = pd.DataFrame({"期": periods, "日銀の見通し": list(BOJ_PLAN.values()), **columns})
    return Table("forecast/boj_holdings", table, {c: 1 for c in columns})


def forward_rate(short: float, long: float, short_years: int = 5, long_years: int = 15) -> float:
    """今の金利から計算できる、short_years 後に始まる (long_years − short_years) 年物の金利(%)。

    f = [(1+y_long)^long / (1+y_short)^short]^(1/(long−short)) − 1(7.4.4節の確かめ1.)。
    """
    y_s, y_l = short / 100, long / 100
    ratio = (1 + y_l) ** long_years / (1 + y_s) ** short_years
    return (ratio ** (1 / (long_years - short_years)) - 1) * 100


def jgb10y_check_tables(forecast: ProjectionResults, levels: pd.DataFrame, market: pd.DataFrame) -> list[Table]:
    """10年物国債の金利の予測の確かめ1.と2.(7.4.4節)。確かめ3.は validate/jgb10y_bias。"""
    if MARKET_DATE not in market.index:
        raise ValueError(f"国債金利情報に {MARKET_DATE} の値がない")
    short, long = (float(market.loc[MARKET_DATE, t]) for t in (SHORT_TENOR, LONG_TENOR))
    origin = projection.ORIGIN
    spread_now = float(levels.loc[origin, JGB10Y] - levels.loc[origin, POLICY_RATE])
    # 値は1組しかないので、項目を縦に並べる(横に並べると見出しが長く、論文の幅に収まらない)。
    # 基準日は、値の列を数値のまま右に寄せるため、行にせず項目の名前に入れる
    market_items = {
        f"{SHORT_TENOR}物の金利({MARKET_DATE})(%)": short,
        f"{LONG_TENOR}物の金利({MARKET_DATE})(%)": long,
        f"5年後に始まる10年物の金利 f({MARKET_DATE})(%)": forward_rate(short, long),
        f"長短金利差の実績({origin})(%ポイント)": spread_now,
    }
    market_table = pd.DataFrame({"項目": list(market_items), "値": list(market_items.values())})

    s = forecast.summary
    last = _periods(s, JGB10Y, False)[-1]  # 予測の最後の期
    rows = []

    def add(label: str, indicator: str, period: str) -> None:
        row = {"項目": label}
        for scenario in (A, B):
            r = _rows(s, indicator, scenario).loc[period]
            for name, q in zip(_COLUMNS_SCENARIO, ("q50", "q05", "q95")):
                row[f"{scenario} {name}"] = r[q]
        rows.append(row)

    add("10年物国債の金利(2031Q2)(%)", JGB10Y, "2031Q2")
    add(f"10年物国債の金利({last})(%)", JGB10Y, last)
    add(f"政策金利({last})(%)", POLICY_RATE, last)
    level = forecast.paths["level"]
    row = {"項目": f"長短金利差({last})(%ポイント)"}
    for scenario in (A, B):
        spread = (
            level.sel(scenario=scenario, variable=JGB10Y, period=[last])
            - level.sel(scenario=scenario, variable=POLICY_RATE, period=[last])
        ).to_numpy()
        for name, values in zip(_COLUMNS_SCENARIO, _draw_quantiles(spread)):
            row[f"{scenario} {name}"] = float(values[0])
    rows.append(row)
    final_year = _periods(s, "nominal_growth_fy", True)[-1]
    add(f"名目GDP成長率({final_year}年度)(%)", "nominal_growth_fy", final_year)
    add(f"r − g({final_year}年度)(%ポイント)", "rate_minus_growth_fy", final_year)
    checks = pd.DataFrame(rows)
    return [
        Table(
            "forecast/jgb10y_market",
            market_table,
            {"値": 3},
        ),
        Table("forecast/jgb10y_checks", checks, {c: DIGITS for c in checks.columns if c != "項目"}),
    ]


# ---------------------------------------------------------------------------
# 感度分析を並べる表
# ---------------------------------------------------------------------------


def case_label(name: str, meta: Mapping) -> str:
    """場合の短い名前(表の行と図の目盛りに用いる)。"""
    changed = meta.get("changed", {})
    if name.startswith("supplementary_"):
        return f"補正予算({changed['ratio']:g}倍)"
    if name.startswith(ELASTICITY_PREFIX):
        suffix = name.removeprefix(ELASTICITY_PREFIX)
        where = {"low": "信頼区間の下端", "high": "信頼区間の上端"}.get(suffix)
        return f"税収弾性値 {changed['e']:.2f}" + (f"({where})" if where else "")
    short = {
        "shares_low": "官の負担割合の低め",
        "shares_high": "官の負担割合の高め",
        "front_loaded": "官の投資を前の年度に厚くする",
        "var_only_debt": "VARだけで求めた債務残高(付録)",
        "no_clip_in_var": "日銀保有割合をVARの中で切り詰めない",
        "same_holdings_as_a": "Bでも日銀の保有額をAと同じにする",
    }
    return short.get(name, str(meta.get("description", name)))


def _all_results(
    forecast: ProjectionResults, cases: Mapping[str, ProjectionResults]
) -> list[tuple[str, str, ProjectionResults]]:
    """(名前, 表に書く名前, 結果) を本体、場合の順に並べる。"""
    return [("main", MAIN, forecast)] + [(n, case_label(n, r.meta), r) for n, r in cases.items()]


SENSITIVITY_CASE_WIDTH = r"11\zw"
"""A・B・B−A を並べた11列の感度分析の表で、場合の名前の列の幅。長い名前(「日銀保有割合をVARの中で切り詰めない」など)を
折り返さないと、論文の幅を超えるため。"""


def sensitivity_tables(
    forecast: ProjectionResults,
    cases: Mapping[str, ProjectionResults],
    endogenous: Sequence[VariableSpec],
    labels: Mapping[str, tuple[str, str]],
    specs: Mapping[str, VariableSpec],
) -> list[Table]:
    everything = _all_results(forecast, cases)
    forms = {spec.name: spec.form for spec in endogenous}
    out: list[Table] = []
    for indicator, period in SENSITIVITY_POINTS:
        if indicator == "tax_return_share_fy":
            columns = {k: [] for k in _COLUMNS_SCENARIO}
            for _, label, r in everything:
                for k, v in _b_columns(r.summary, indicator, [period]).items():
                    columns[k].append(v[0])
        else:
            columns = {}
            for _, label, r in everything:
                for k, v in _scenario_columns(r.summary, indicator, [period]).items():
                    columns.setdefault(k, []).append(v[0])
        table = pd.DataFrame({"場合": [label for _, label, _ in everything], **columns})
        if indicator == "tax_return_share_fy":
            # シナリオBだけの値で、4列の表は見出しを1段にしても収まる
            out.append(Table(f"sensitivity/{indicator}", table, _decimals(list(columns), DIGITS)))
        else:
            out.append(
                Table(
                    f"sensitivity/{indicator}",
                    table,
                    _decimals(list(columns), DIGITS),
                    groups=_scenario_groups(list(columns)),
                    widths={"場合": SENSITIVITY_CASE_WIDTH},
                )
            )
        if forms.get(indicator) is Form.LOG100:
            pct: dict[str, list] = {}
            for _, _, r in everything:
                for k, v in _diff_columns(r.summary, f"{indicator}_pct", [period]).items():
                    pct.setdefault(k, []).append(v[0])
            table = pd.DataFrame({"場合": [label for _, label, _ in everything], **pct})
            out.append(
                Table(f"sensitivity/{indicator}_pct", table, _decimals(list(pct), DIGITS), groups=_scenario_groups(list(pct)))
            )

    # 税収弾性値の場合ごとの、債務の増え方の内訳(7.6節)
    parts = []
    for name, label, r in everything:
        if name == "main" or name.startswith(ELASTICITY_PREFIX):
            t = decomposition_table("", r.summary, labels).table
            parts.append(t.assign(場合=label)[["場合", *t.columns]])
    decomposition = pd.concat(parts, ignore_index=True)
    out.append(
        Table("sensitivity/decomposition", decomposition, _decimals(list(decomposition.columns[3:]), DIGITS))
    )

    # 上乗せ分そのものを替えた場合の、年度ごとの上乗せ分。
    # 行を「場合：処置変数」、列を年度にする(場合×処置変数を列に並べると、論文の幅を大きく超えるため)。
    # LaTeX では場合を区分の見出しの行にする
    if forecast.addon_annual is None:
        raise ValueError("本体の addon_annual(data/scenarios/addon_annual.csv)が渡されていない")
    years = list(forecast.addon_annual.index)
    rows: list[dict[str, object]] = []
    for name, label, r in everything:
        if name != "main" and name not in TREATMENT_CASES:
            continue
        if r.addon_annual is None:
            raise ValueError(f"{name} の addon_annual.csv がない")
        table = r.addon_annual.reindex(years)
        for column in table.columns:
            rows.append(
                {"場合": f"{label}：{specs[column].label}",
                 **{f"{y}年度": v for y, v in zip(years, table[column].to_numpy())}}
            )
    addon_table = pd.DataFrame(rows)
    out.append(
        Table("sensitivity/addon_annual", addon_table, {c: DIGITS for c in addon_table.columns[1:]}, row_groups="場合")
    )
    return out


# ---------------------------------------------------------------------------
# シナリオの差の要因別分解(7.7節)
# ---------------------------------------------------------------------------

SCENARIO_DRIVER_TARGETS = (REAL_GDP, "cpi")
"""シナリオの差を要因に分けて示す変数(7.7節。シナリオBで実質GDPが高くならない理由と、物価が上がる理由)。"""

SCENARIO_DRIVER_COEFFICIENTS: tuple[tuple[str, str], ...] = (
    (REAL_GDP, factor_name(FACTOR_TREATMENT, "industry_spending")),
    (REAL_GDP, factor_name(FACTOR_TREATMENT, "public_investment")),
    (REAL_GDP, factor_name(FACTOR_LAGS, "cpi")),
    ("cpi", factor_name(FACTOR_TREATMENT, "industry_spending")),
    ("cpi", factor_name(FACTOR_TREATMENT, "public_investment")),
    ("cpi", FACTOR_OWN_LAGS),
)
"""係数の表に載せる(式, 要因)。処置変数と消費者物価指数のラグ(7.7節「係数」)。"""

ZERO_TOLERANCE = 1e-12
"""両シナリオで同じ値が入るため差が0になる要因(定数項・外生変数・ダミー変数)を、表から除くときの許容。"""


def scenario_driver_tables(forecast: ProjectionResults, specs: Mapping[str, VariableSpec]) -> list[Table]:
    """シナリオの差の要因別分解の表(7.7節)。内訳と係数の2つ。"""
    if forecast.drivers is None:
        raise ReportMismatchError("シナリオの差の要因別分解の表がない。forecast --drivers を実行すること。")
    t = forecast.drivers
    return [
        scenario_drivers_table(t[forecast_stage.DRIVERS], t[forecast_stage.DRIVER_PATHS], forecast.summary, specs),
        scenario_driver_coefficients_table(t[forecast_stage.DRIVER_COEFFICIENTS], specs),
    ]


def scenario_drivers_table(
    contributions: pd.DataFrame,
    paths: pd.DataFrame,
    summary: pd.DataFrame,
    specs: Mapping[str, VariableSpec],
) -> Table:
    """誤差を0にした経路の差(B − A)を、要因ごとに予測期間の終わりまで足し上げた表(行が要因、列が変数)。

    値は自然対数の100倍(おおよそ%)。差が0の要因の行は除く。最後に、要因の合計(誤差を0にした経路の差)と、
    比べるために差の分布の中央値(B ÷ A − 1。%)を置く(7.7節「限界」)。
    """
    rows = contributions[contributions["variable"].isin(SCENARIO_DRIVER_TARGETS)]
    total = rows.pivot_table(index="factor", columns=["variable", "scenario"], values="contribution", aggfunc="sum")
    order = list(dict.fromkeys(rows["factor"]))
    diff = pd.DataFrame(
        {name: total[(name, B)] - total[(name, A)] for name in SCENARIO_DRIVER_TARGETS}
    ).loc[order]
    diff = diff[(diff.abs() > ZERO_TOLERANCE).any(axis=1)]
    # 合計は、経路の差と一致する(decompose の内訳の合計は経路の変化と一致し、起点は両シナリオで同じ)
    ends = paths[paths["period"] == paths["period"].max()].set_index(["variable", "scenario"])["path"]
    path_diff = [ends[(name, B)] - ends[(name, A)] for name in SCENARIO_DRIVER_TARGETS]
    last = str(paths["period"].max())
    median = [
        float(_rows(summary, f"{name}_pct" if specs[name].form is Form.LOG100 else name, DIFF).loc[last, "q50"])
        for name in SCENARIO_DRIVER_TARGETS
    ]
    labels = [_factor_label(f, specs) for f in diff.index]
    labels += ["合計(誤差を0にした経路の差)", "差の分布の中央値(B ÷ A − 1、%)"]
    values = [*diff.to_numpy(), path_diff, median]
    columns = [specs[name].label for name in SCENARIO_DRIVER_TARGETS]
    table = pd.DataFrame(values, columns=columns)
    table.insert(0, "要因", labels)
    # 「消費者物価指数(生鮮食品を除く総合)」のように長い列の名前は、かっこの前で見出しを2段にする(論文の幅に収めるため)
    groups = {c: (c[: c.index("(")], c[c.index("("):]) for c in columns if "(" in c}
    return Table("forecast/scenario_drivers", table, {c: 2 for c in columns}, groups=groups)


def scenario_driver_coefficients_table(coefficients: pd.DataFrame, specs: Mapping[str, VariableSpec]) -> Table:
    """実質GDPと消費者物価指数の式の、処置変数と消費者物価指数のラグの係数(ラグについての和)の平均と90%区間。

    論文の幅に収めるため、消費者物価指数の名前から「(生鮮食品を除く総合)」を除く(論文の表の注で断る)。
    """
    cpi = specs["cpi"].label
    short = cpi.split("(")[0]
    indexed = coefficients.set_index(["equation", "factor"])
    records = []
    for equation, factor in SCENARIO_DRIVER_COEFFICIENTS:
        if (equation, factor) not in indexed.index:
            raise ValueError(f"driver_coefficients.csv に {equation}・{factor} の行がない")
        c = indexed.loc[(equation, factor)]
        records.append(
            {"式": specs[equation].label.replace(cpi, short), "係数": _factor_label(factor, specs).replace(cpi, short),
             "平均": c["mean"], "5%点": c["q05"], "95%点": c["q95"]}
        )
    return Table(
        "forecast/scenario_driver_coefficients", pd.DataFrame(records), {"平均": 4, "5%点": 4, "95%点": 4}
    )


# ---------------------------------------------------------------------------
# VARだけの差が大きくなる理由の確かめ(7.6節)
# ---------------------------------------------------------------------------

DRIVER_CASE = "var_only_debt"
"""VARだけの差が大きくなる理由の確かめの表を持つ場合。"""


def _debt_factor_label(factor: str, specs: Mapping[str, VariableSpec]) -> str:
    fixed = {sensitivity.RESIDUAL: "項で説明できない残り", sensitivity.CHANGE: "実際の変化"}
    return fixed.get(factor) or _factor_label(factor, specs)


def _drop_own_lags_row(table: pd.DataFrame) -> pd.DataFrame:
    """債務残高の式では0になる「ほかの変数のラグ：債務残高」の行を除く。"""
    return table[table["factor"] != factor_name(FACTOR_LAGS, projection.DEBT)]


def debt_driver_tables(result: ProjectionResults, specs: Mapping[str, VariableSpec]) -> list[Table]:
    """VARだけで求めた債務残高の差が大きくなる理由の確かめの表(sensitivity.debt_drivers の結果から5つ)。"""
    if result.drivers is None:
        raise ReportMismatchError(f"{DRIVER_CASE} に理由の確かめの表がない。sensitivity を回し直すこと。")
    name = f"sensitivity/{DRIVER_CASE}"
    t = result.drivers

    breakdown = _drop_own_lags_row(t[sensitivity.DRIVERS])
    breakdown = breakdown[breakdown["contribution"] != 0.0]
    drivers_table = pd.DataFrame(
        {
            "要因": [_factor_label(f, specs) for f in breakdown["factor"]],
            "寄与": breakdown["contribution"].to_numpy(),
            "兆円に直した寄与": breakdown["yen"].to_numpy(),
        }
    )
    total = {"要因": "合計", "寄与": breakdown["contribution"].sum(),
             "兆円に直した寄与": breakdown["yen"].sum()}
    drivers_table = pd.concat([drivers_table, pd.DataFrame([total])], ignore_index=True)
    # 1円あたりの値は処置変数の行にしかないため、別の表にする(表に空いたマスを作らない)
    treatments = breakdown.dropna(subset=["per_yen"])
    per_yen_table = pd.DataFrame(
        {
            "処置変数": [_factor_label(f, specs).removeprefix("処置変数：") for f in treatments["factor"]],
            "兆円に直した寄与": treatments["yen"].to_numpy(),
            "上乗せ分の累計(兆円)": treatments["addon_total"].to_numpy(),
            "上乗せ分1円あたり(円)": treatments["per_yen"].to_numpy(),
        }
    )

    terms = _drop_own_lags_row(t[sensitivity.DEBT_TERMS])
    terms_table = terms.assign(factor=[_debt_factor_label(f, specs) for f in terms["factor"]])
    terms_table = terms_table.rename(columns={"factor": "要因"})
    # 「1994〜2007年」を「1994〜」と「2007年」の2段に折り、論文の幅に収める(表9.3)
    terms_groups = {c: (f"{c.partition('〜')[0]}〜", c.partition("〜")[2]) for c in terms_table.columns[1:] if "〜" in c}

    yearly = t[sensitivity.YEARLY_CONTRIBUTIONS]
    yearly_table = pd.DataFrame(
        {
            "年": [f"{int(y)}年" for y in yearly["year"]],
            "産業向け政府支出の値の平均(中心化)": yearly["mean"].to_numpy(),
            "寄与": yearly["contribution"].to_numpy(),
            "割合(%)": yearly["share"].to_numpy(),
        }
    )

    refit = t[sensitivity.REFIT]
    fixed = {
        sensitivity.POSTERIOR_MEAN: "事後平均",
        sensitivity.FULL_PERIOD: "求め直した値(全期間)",
        sensitivity.BENCHMARK: "会計上の関係に当たる目安",
    }
    refit_table = pd.DataFrame(
        {
            "求め方": [fixed.get(c, f"求め直した値({c}を外す)") for c in refit["case"]],
            "係数": refit["coefficient"].to_numpy(),
        }
    )
    return [
        Table(f"{name}/drivers", drivers_table, {c: 2 for c in drivers_table.columns[1:]}, row_groups="要因"),
        Table(f"{name}/per_yen", per_yen_table, {c: 2 for c in per_yen_table.columns[1:]}),
        Table(f"{name}/debt_terms", terms_table, {c: 2 for c in terms_table.columns[1:]},
              groups=terms_groups, row_groups="要因"),
        Table(f"{name}/yearly_contributions", yearly_table, {c: 1 if c != yearly_table.columns[1] else 2
                                                              for c in yearly_table.columns[1:]}),
        Table(f"{name}/refit", refit_table, {"係数": 4}),
    ]


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------


def _to_level(values: np.ndarray, form: Form) -> np.ndarray:
    return np.exp(values / 100) if form is Form.LOG100 else values


def _quantile_band(rows: pd.DataFrame, label: str, form: Form, index: Sequence[str]) -> Band:
    """quantiles.csv の行(1つの起点・変数)から帯を作る。分位点は単調な変換で元の単位に戻せる。"""

    def col(q: str) -> pd.Series:
        return pd.Series(_to_level(rows[q].to_numpy(), form), index=list(index))

    return Band(label, col("q50"), col("q05"), col("q95"), col("q25"), col("q75"))


def _quarter_labels(start: pd.Period, end: pd.Period) -> tuple[str, ...]:
    return tuple(str(p) for p in pd.period_range(start, end, freq="Q"))


def _actual(levels: pd.DataFrame, column: str, start: pd.Period, end: pd.Period) -> pd.Series:
    s = levels.loc[start:end, column]
    return pd.Series(s.to_numpy(), index=[str(p) for p in s.index])


def validate_jgb10y_figure(v: ValidateResults, levels: pd.DataFrame, specs: Mapping[str, VariableSpec]) -> BandFigure:
    """テスト期間の5つの起点の、10年物国債の金利の予測と実績(7.4.4節の確かめ3.)。"""
    q = v.quantiles
    rows = q[(q["period_kind"] == TEST) & (q["variable"] == JGB10Y) & _selected_rows(q, v.selected)]
    origins = sorted(rows["origin"].astype(str).unique())
    first = pd.Period(origins[0], freq="Q") - VALIDATE_HISTORY
    last = FULL_SAMPLE[-1]
    bands = []
    for origin in origins:
        r = rows[rows["origin"].astype(str) == origin].sort_values("horizon")
        index = [str(pd.Period(origin, freq="Q") + int(h)) for h in r["horizon"]]
        band = _quantile_band(r, f"{origin}起点", Form.LEVEL, index)
        bands.append(Band(band.label, band.median, band.lower, band.upper))  # 重なるため50%の帯は描かない
    spec = specs[JGB10Y]
    panel = BandPanel(
        title=spec.label,
        unit=spec.unit,
        labels=_quarter_labels(first, last),
        bands=tuple(bands),
        actual=_actual(levels, JGB10Y, first, last),
        tick_every=4,
    )
    return BandFigure("validate/jgb10y", (panel,), columns=1)


def validate_selection_figure(
    v: ValidateResults, levels: pd.DataFrame, specs: Mapping[str, VariableSpec]
) -> BandFigure:
    """選定期間の起点ごとの、目的変数3つの予測と実績(README results/validate/ の quantiles.csv の使い道)。"""
    q = v.quantiles
    rows = q[(q["period_kind"] == SELECTION) & _selected_rows(q, v.selected)]
    origins = sorted(rows["origin"].astype(str).unique())
    panels = []
    for origin in origins:  # 起点を行、目的変数を列に並べる
        for variable in TARGETS:
            spec = specs[variable]
            r = rows[(rows["origin"].astype(str) == origin) & (rows["variable"] == variable)].sort_values("horizon")
            start = pd.Period(origin, freq="Q")
            index = [str(start + int(h)) for h in r["horizon"]]
            first = start - VALIDATE_HISTORY
            last = start + int(r["horizon"].max())
            panels.append(
                BandPanel(
                    title=f"{spec.label}({origin}起点)",
                    unit=_short_unit(spec.unit),
                    labels=_quarter_labels(first, last),
                    bands=(_quantile_band(r, "予測", spec.form, index),),
                    actual=_actual(levels, variable, first, min(last, FULL_SAMPLE[-1])),
                    tick_every=VALIDATE_HISTORY,
                )
            )
    return BandFigure("validate/selection", tuple(panels), columns=len(TARGETS), row_height=1.25)


def _diff_unit(unit: str) -> str:
    """差の単位。% で表す値の差は %ポイントにする。"""
    return "%ポイント" if unit == "%" else unit


def _short_unit(unit: str) -> str:
    """縦軸の名前を、括弧の補足を除いた短いものにする(小さな枠を並べる図で、軸の名前が枠に収まるように)。"""
    return unit.split("(")[0]


def _summary_band(summary: pd.DataFrame, indicator: str, scenario: str, label: str, periods: Sequence[str]) -> Band:
    rows = _rows(summary, indicator, scenario).loc[list(periods)]
    index = [_period_label(p) for p in periods]
    return Band(
        label,
        pd.Series(rows["q50"].to_numpy(), index=index),
        pd.Series(rows["q05"].to_numpy(), index=index),
        pd.Series(rows["q95"].to_numpy(), index=index),
    )


def debt_to_gdp_history(levels: pd.DataFrame) -> pd.Series:
    """過去の債務残高対GDP比(6.5.2節と同じ式。最初の3期は直近4四半期がそろわないため除く)。"""
    nominal = ac.nominal_gdp(levels[REAL_GDP], levels[DEFLATOR]).to_numpy()
    ratio = ac.debt_to_gdp(levels[DEBT].to_numpy(), nominal)
    return pd.Series(ratio, index=levels.index).dropna()


def _history(levels: pd.DataFrame, indicator: str) -> pd.Series:
    series = debt_to_gdp_history(levels) if indicator == "debt_to_gdp" else levels[indicator]
    series = series.loc[HISTORY_START:]
    return pd.Series(series.to_numpy(), index=[str(p) for p in series.index])


def scenario_figures(
    forecast: ProjectionResults,
    levels: pd.DataFrame,
    endogenous: Sequence[VariableSpec],
    labels: Mapping[str, tuple[str, str]],
) -> list[BandFigure]:
    """シナリオA・Bの予測分布(過去の値の続き)と、差の分布(7.5節)。"""
    s = forecast.summary
    forecast_periods = _periods(s, JGB10Y, False)
    history = _quarter_labels(HISTORY_START, FULL_SAMPLE[-1])
    forms = {spec.name: spec.form for spec in endogenous}
    plot_labels = {spec.name: spec.plot_label for spec in endogenous if spec.plot_label is not None}

    def level_panel(indicator: str) -> BandPanel:
        title, unit = labels[indicator]
        return BandPanel(
            title=title,
            unit=unit,
            labels=history + tuple(forecast_periods),
            bands=tuple(_summary_band(s, indicator, sc, f"シナリオ{sc}", forecast_periods) for sc in (A, B)),
            actual=_history(levels, indicator),
            tick_every=8,
        )

    def diff_panel(indicator: str) -> BandPanel:
        # 後ろに「の差(B − A)」が付いて長くなるため、改行の位置を決めた題(plot_label)があればそれを使う
        title, unit = labels[indicator]
        title = plot_labels.get(indicator, title)
        if forms.get(indicator) is Form.LOG100:
            indicator, unit = f"{indicator}_pct", "%(B ÷ A − 1)"
        else:
            unit = _diff_unit(unit)
        return BandPanel(
            title=f"{title}の差(B − A)",
            unit=unit,
            labels=tuple(forecast_periods),
            bands=(_summary_band(s, indicator, DIFF, "B − A", forecast_periods),),
            zero_line=True,
            tick_every=4,
        )

    others = [spec.name for spec in endogenous if spec.name not in MAIN_VARIABLES]
    return [
        BandFigure("forecast/scenarios", tuple(level_panel(i) for i in MAIN_VARIABLES), columns=2),
        BandFigure("forecast/differences", tuple(diff_panel(i) for i in MAIN_VARIABLES), columns=2),
        BandFigure("forecast/scenarios_other", tuple(level_panel(i) for i in others), columns=2),
        BandFigure("forecast/differences_other", tuple(diff_panel(i) for i in others), columns=2),
    ]


def hypothesis_figure(
    forecast: ProjectionResults, levels: pd.DataFrame, labels: Mapping[str, tuple[str, str]]
) -> BandFigure:
    """債務残高対GDP比と、仮説の確かめ方の3つ(6.5.4節)。ネットの利払い費は額と名目GDP比の両方。
    債務残高対GDP比を最初に置く(hypothesis_differences と同じ順)。"""
    s = forecast.summary
    years = _periods(s, "interest_fy", True)
    year_labels = tuple(_period_label(y) for y in years)

    def year_panel(indicator: str, scenarios: Sequence[str], zero: bool = False) -> BandPanel:
        title, unit = labels[indicator]
        bands = tuple(
            _summary_band(s, indicator, sc, f"シナリオ{sc}", _periods(s, indicator, True)) for sc in scenarios
        )
        return BandPanel(title, unit, year_labels, bands, zero_line=zero)

    quarters = _periods(s, "debt_to_gdp", False)
    title, unit = labels["debt_to_gdp"]
    debt = BandPanel(
        title,
        unit,
        tuple(quarters),
        tuple(_summary_band(s, "debt_to_gdp", sc, f"シナリオ{sc}", quarters) for sc in (A, B)),
        tick_every=4,
    )
    panels = (
        debt,
        year_panel("interest_fy", (A, B)),
        year_panel("interest_to_gdp_fy", (A, B)),
        year_panel("rate_minus_growth_fy", (A, B), zero=True),
        year_panel("tax_return_share_fy", (B,), zero=True),
    )
    return BandFigure("forecast/hypothesis", panels, columns=2)


HYPOTHESIS_DIFFERENCES = ("debt_to_gdp", "interest_fy", "interest_to_gdp_fy", "rate_minus_growth_fy")
"""図 hypothesis_differences に差(B − A)を描く指標。債務残高対GDP比を最初に置く(骨太の方針2026で財政運営の目標の
中核とされた指標のため。仕様書9章)。税収として返ってきた割合はシナリオBだけの値のため描かない。"""


def hypothesis_differences_figure(forecast: ProjectionResults, labels: Mapping[str, tuple[str, str]]) -> BandFigure:
    """仮説の確かめに用いる指標の、2つのシナリオの差(B − A)の分布(6.5.4節)。図 hypothesis の前に示す。"""
    s = forecast.summary

    def panel(indicator: str) -> BandPanel:
        title, unit = labels[indicator]
        fiscal = indicator.endswith("_fy")
        periods = _periods(s, indicator, fiscal)
        return BandPanel(
            title=f"{title}の差(B − A)",
            unit=_diff_unit(unit),
            labels=tuple(_period_label(p) for p in periods),
            bands=(_summary_band(s, indicator, DIFF, "B − A", periods),),
            zero_line=True,
            tick_every=1 if fiscal else 4,
        )

    return BandFigure("forecast/hypothesis_differences", tuple(panel(i) for i in HYPOTHESIS_DIFFERENCES), columns=2)


def bounds_figure(forecast: ProjectionResults) -> BandFigure:
    """範囲の端に当たった組の割合の、期ごとの推移(7.4.4節)。"""
    b = forecast.bounds
    periods = tuple(str(p) for p in b[b["scenario"] == A]["period"])

    def panel(column: str, title: str) -> BandPanel:
        bands = []
        for sc in (A, B):
            values = b[b["scenario"] == sc][column].to_numpy() * 100
            bands.append(Band(f"シナリオ{sc}", pd.Series(values, index=list(periods))))
        return BandPanel(title, "組の割合(%)", periods, tuple(bands), tick_every=4)

    return BandFigure(
        "forecast/bounds",
        (
            panel("boj_share_at_bound", "日銀保有割合が下限か上限に当たった組"),
            panel("policy_rate_below_min", "政策金利が推定期間の最小値を下回った組"),
        ),
        columns=2,
    )


def sensitivity_figure(
    forecast: ProjectionResults,
    cases: Mapping[str, ProjectionResults],
    endogenous: Sequence[VariableSpec],
    labels: Mapping[str, tuple[str, str]],
) -> tuple[IntervalFigure, IntervalFigure]:
    """本体と感度分析の場合ごとの、差(B − A)の中央値と90%区間。付録の場合は分けて示す。

    論文では上の1段(3枠)と下の2段(6枠)を別のページに置くため、2枚に分けて返す。枠の大きさをそろえるため、どちらも3列で描く。
    """
    everything = _all_results(forecast, cases)
    forms = {spec.name: spec.form for spec in endogenous}
    panels = []
    for indicator, period in SENSITIVITY_POINTS:
        title, unit = labels[indicator]
        scenario = DIFF
        name = indicator
        if indicator == "tax_return_share_fy":
            scenario = B
            title = f"{title}\n({_period_label(period)})"
        else:
            if forms.get(indicator) is Form.LOG100:
                name, unit = f"{indicator}_pct", "%(B ÷ A − 1)"
            else:
                unit = _diff_unit(unit)
            title = f"{title}\nの差({_period_label(period)})"
        rows = []
        for case, label, r in everything:
            row = _rows(r.summary, name, scenario).loc[period]
            group = MAIN if case == "main" else ("付録" if case in APPENDIX_CASES else "感度分析")
            rows.append({"label": label, "q05": row["q05"], "q50": row["q50"], "q95": row["q95"], "group": group})
        table = pd.DataFrame(rows)
        order = {MAIN: 0, "感度分析": 1, "付録": 2}
        table = table.sort_values("group", key=lambda g: g.map(order), kind="stable").reset_index(drop=True)
        panels.append(IntervalPanel(title, unit, table))
    # 9枠を1枚にすると1ページに収まらず、手前のページに空きができるため、上の1段と下の2段の2枚に分ける
    return (
        IntervalFigure("sensitivity/differences_1", tuple(panels[:3]), columns=3),
        IntervalFigure("sensitivity/differences_2", tuple(panels[3:]), columns=3),
    )


