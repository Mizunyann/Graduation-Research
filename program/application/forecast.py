"""forecast 段階：本番の推定と、シナリオA・Bの予測(README 3章、Research-Spec.md 4章の6.、6.5節、7章)。

- 選んだハイパーパラメータで、全期間のデータから推定し直す。推定し直しの手順は validate と同じ(7.4.3節)。
  - 発散があれば、歩幅を合わせるときの目標(target_accept)を上げて推定し直す。
  - 発散がなくなった目標で R-hat か ESS が目安を満たさなければ、ウォームアップの回数と取り出す組の数を
    増やして1回だけ推定し直す。
- 推定の結果(fit.nc)を書き、その sha256 を目印として meta.json に記録する。meta.json には、用いた
  ハイパーパラメータ、MCMC の基準の設定と実際に用いた設定、収束の指標、推定し直す前の回の指標、
  2026Q2時点で固定した値、用いた税収弾性値、入力ファイルの sha256 も書く。
- 推定し直しても収束の目安を満たさなければ、fit.nc と meta.json だけを残し、予測はせずに止める。
- 予測と事後計算は projection が行い、ここでは結果(paths.nc、summary.csv、bounds.csv)を書く。
- forecast --drivers(run_drivers)は、推定はやり直さず、保存した fit.nc を読み直して、シナリオの差の要因別分解
  (7.7節)の表を書く。読み込んだ fit.nc は、始める前に forecast の記録と照らす(projection.check_fit)。

書き出しの部品は実装が1つのため ports で宣言せず、main.py から Outputs として受け取る。
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass

import pandas as pd
import xarray as xr

from application import projection
from application.ports import DataSource, Diagnostics, FittedModel, Forecaster
from application.validate import NotConvergedError, Setting, setting_lengths
from core.dummies import Dummy
from core.hyperparams import Hyperparams
from core.variable_spec import VariableSpec


@dataclass(frozen=True)
class Outputs:
    """forecast が書くもの(results/forecast/)。

    Attributes:
        write_fit: 推定の結果(FittedModel.to_dataset)を書き、書いたファイルの sha256 を返す。
        write_paths: 組・四半期・年度ごとの値(projection.project の Dataset)。
        write_summary: 要約(projection.summarize の表)。
        write_bounds: 範囲の端に当たった経路の割合(projection.bounds の表)。
        write_meta: 目印と設定(meta.json)。
    """

    write_fit: Callable[[xr.Dataset], str]
    write_paths: Callable[[xr.Dataset], None]
    write_summary: Callable[[pd.DataFrame], None]
    write_bounds: Callable[[pd.DataFrame], None]
    write_meta: Callable[[Mapping], None]


@dataclass(frozen=True)
class DriverOutputs:
    """forecast --drivers が書くもの(results/forecast/drivers/)。

    Attributes:
        write_table: 表の名前(DRIVER_TABLES の1つ)と表を受け取って書く。
        write_meta: 用いた fit.nc の sha256(report が forecast の記録と照らす)。
    """

    write_table: Callable[[str, pd.DataFrame], None]
    write_meta: Callable[[Mapping], None]


DRIVERS = "drivers"
DRIVER_PATHS = "driver_paths"
DRIVER_COEFFICIENTS = "driver_coefficients"
DRIVER_TABLES = (DRIVERS, DRIVER_PATHS, DRIVER_COEFFICIENTS)
"""シナリオの差の要因別分解(7.7節)の表の名前。

- drivers：シナリオ・期・変数・要因ごとの、各期の変化の内訳(列 scenario、period、variable、factor、contribution)。
- driver_paths：誤差を0にした経路(列 scenario、period、variable、start、path)。
- driver_coefficients：係数をラグについて足した和の要約(FittedModel.coefficient_summary)。

どの変数を論文に載せるかは report が選ぶため、ここではすべての内生変数を書く。"""


@dataclass(frozen=True)
class Attempt:
    """推定1回の記録。"""

    setting: Setting
    diagnostics: Diagnostics
    seconds: float

    def to_record(self) -> dict:
        return {
            **asdict(self.setting),
            **asdict(self.diagnostics),
            "converged": self.diagnostics.converged,
            "seconds": self.seconds,
        }


def estimate(
    model: pd.DataFrame,
    specs: Sequence[VariableSpec],
    hyperparams: Hyperparams,
    bvars: Mapping[Setting, Forecaster],
    report: Callable[[str], None] = lambda message: None,
) -> tuple[FittedModel, list[Attempt]]:
    """全期間のデータで推定する。目安を満たさなければ、validate と同じ手順で推定し直す(7.4.3節)。

    Returns:
        (用いる推定の結果, 推定した回の記録)。記録の最後が用いた回。最後の目標でも発散が残った回と、
        組を増やして推定し直した回は、目安を満たさなくても用いる回とする(呼ぶ側が止める)。
    """
    lengths = setting_lengths(bvars)
    levels = list(lengths)
    attempts: list[Attempt] = []

    def once(setting: Setting) -> FittedModel:
        report(f"推定：{setting.describe()}")
        start = time.perf_counter()
        fit = bvars[setting].fit(model, specs, hyperparams)
        diagnostics = fit.diagnostics()
        if diagnostics is None:
            raise ValueError("本番の推定は MCMC の手法に限る(収束の指標がない)")
        attempts.append(Attempt(setting, diagnostics, time.perf_counter() - start))
        report(
            f"  R-hat 最大 {diagnostics.max_rhat:.4f}、ESS 最小 "
            f"{min(diagnostics.min_ess_bulk, diagnostics.min_ess_tail):.0f}、発散 {diagnostics.divergences}"
            f"({attempts[-1].seconds:.0f}秒)"
        )
        return fit

    for level in levels:
        base, longer = lengths[level]
        fit = once(base)
        diagnostics = attempts[-1].diagnostics
        if diagnostics.converged or (diagnostics.divergences > 0 and level == levels[-1]):
            return fit, attempts
        if diagnostics.divergences > 0:
            report("  発散があるため、目標を上げて推定し直す")
            continue
        report("  R-hat か ESS が目安を満たさないため、組を増やして推定し直す")
        return once(longer), attempts
    raise AssertionError("到達しない")


def elasticity_from_record(record: Mapping) -> projection.Elasticity:
    """tax_elasticity.json の値から、予算の制約に用いる税収弾性値と T/Y を取り出す。"""
    return projection.Elasticity(
        e0=float(record["e0"]), e1=float(record["e1"]), tax_to_gdp=float(record["tax_to_gdp"])
    )


def run(
    model: pd.DataFrame,
    specs: Sequence[VariableSpec],
    levels: pd.DataFrame,
    hyperparams: Hyperparams,
    bvars: Mapping[Setting, Forecaster],
    exogenous: pd.DataFrame,
    treatment: pd.DataFrame,
    elasticity_record: Mapping,
    sources: Mapping[str, DataSource],
    mcmc: Mapping[str, object],
    input_hashes: Mapping[str, str],
    log100: Callable[[pd.Series], pd.Series],
    dummy_series: Callable[[Dummy, pd.PeriodIndex], pd.Series],
    outputs: Outputs,
    report: Callable[[str], None] = lambda message: None,
) -> None:
    """本番の推定とシナリオA・Bの予測を行い、結果を書く。

    Args:
        model: モデルに入れる形のデータ(model.csv。ダミー変数を含む)。
        specs: 推定に用いる変数(ダミー変数を含む)の宣言。
        levels: 季節調整をかけた後の、元の水準の過去の系列(levels.csv)。
        hyperparams: validate が選んだハイパーパラメータ(selected.json)。
        bvars: MCMC の設定ごとの手法。目標ごとに、基準の長さと組を増やした長さの2つ(validate と同じ)。
        exogenous: 外生変数の予測期間の値(exogenous.csv)。
        treatment: 処置変数の値の内訳(treatment.csv の形)。
        elasticity_record: 税収弾性値の推定の結果(tax_elasticity.json)。
        sources: 取得先。2026Q2時点で固定する値(projection.interest_base)に用いる。
        mcmc: run.toml の MCMC の基準の設定(meta.json に書く)。
        input_hashes: 入力ファイルの名前から sha256 への対応(meta.json に書く)。
        log100, dummy_series: モデルに入れる形にする部品。
        outputs: 書き出す先。
    """
    base = projection.interest_base(levels, sources)
    elasticity = elasticity_from_record(elasticity_record)
    inputs = projection.ProjectionInputs(
        exogenous=exogenous, treatments=projection.scenario_treatments(treatment)
    )

    fit, attempts = estimate(model, specs, hyperparams, bvars, report)
    fit_hash = outputs.write_fit(fit.to_dataset())
    used = attempts[-1]
    meta = {
        "fit_sha256": fit_hash,
        "hyperparams": asdict(hyperparams),
        "mcmc": dict(mcmc),
        "setting": asdict(used.setting),
        "diagnostics": {**asdict(used.diagnostics), "converged": used.diagnostics.converged},
        "attempts": [a.to_record() for a in attempts],
        "interest_base": asdict(base),
        "elasticity": asdict(elasticity),
        "inputs": dict(input_hashes),
    }
    outputs.write_meta(meta)
    if not used.diagnostics.converged:
        raise NotConvergedError(
            f"本番の推定が収束の目安を満たさない({used.setting.describe()})。fit.nc と meta.json だけを書き、"
            "予測はしない"
        )

    variables = [s for s in specs if not s.is_dummy]
    report("予測と事後計算")
    dataset = projection.project(
        fit, variables, levels, inputs, base, elasticity, log100, dummy_series
    )
    outputs.write_paths(dataset)
    outputs.write_summary(projection.summarize(dataset, {s.name: s.form for s in variables}))
    outputs.write_bounds(projection.bounds(dataset, levels))
    _report_results(dataset, report)


def _report_results(dataset: xr.Dataset, report: Callable[[str], None]) -> None:
    """予測の終わり(2032Q1)の、債務残高対GDP比の差(B − A)の中央値と90%区間を報告する。"""
    ratio = dataset["debt_to_gdp"].isel(period=-1)
    diff = (ratio.sel(scenario=projection.SCENARIO_B) - ratio.sel(scenario=projection.SCENARIO_A)).to_numpy()
    low, mid, high = pd.Series(diff).quantile(list(projection.QUANTILES))
    period = str(dataset["period"].to_numpy()[-1])
    report(f"{period} の債務残高対GDP比の差(B − A)：中央値 {mid:.2f}ポイント(90%区間 {low:.2f}〜{high:.2f})")


def run_drivers(
    fit: FittedModel,
    fit_hash: str,
    forecast_hash: str,
    specs: Sequence[VariableSpec],
    levels: pd.DataFrame,
    exogenous: pd.DataFrame,
    treatment: pd.DataFrame,
    elasticity_record: Mapping,
    sources: Mapping[str, DataSource],
    log100: Callable[[pd.Series], pd.Series],
    dummy_series: Callable[[Dummy, pd.PeriodIndex], pd.Series],
    outputs: DriverOutputs,
    report: Callable[[str], None] = lambda message: None,
) -> None:
    """シナリオの差の要因別分解(7.7節)の表を書く(forecast --drivers)。

    推定はやり直さず、本体の予測と同じ入力と同じ1期ごとの処理(予算の制約による置き換えと日銀保有割合の
    切り詰め)で、誤差を0にした経路を要因に分ける(projection.decompose_scenarios)。

    Args:
        fit: fit.nc から読み直した推定の結果。
        fit_hash: 読み込んだ fit.nc の sha256。
        forecast_hash: forecast が meta.json に記録した fit.nc の sha256。
        specs: 推定に用いた変数(ダミー変数を除く)の宣言。
        ほかは run と同じ。

    Raises:
        projection.FitMismatchError: 読み込んだ fit.nc が、forecast の記録と違う場合。
    """
    projection.check_fit(fit_hash, forecast_hash)
    inputs = projection.ProjectionInputs(
        exogenous=exogenous, treatments=projection.scenario_treatments(treatment)
    )
    base = projection.interest_base(levels, sources)
    elasticity = elasticity_from_record(elasticity_record)
    report("シナリオの差の要因別分解")
    parts = projection.decompose_scenarios(fit, specs, levels, inputs, base, elasticity, log100, dummy_series)
    contributions, paths = [], []
    for scenario, result in parts.items():
        contributions.append(result["contribution"].to_dataframe().reset_index().assign(scenario=scenario))
        start = result["start"].to_series()
        paths.append(
            result["path"].to_dataframe().reset_index().assign(
                scenario=scenario, start=lambda t: t["variable"].map(start)
            )
        )
    outputs.write_table(
        DRIVERS, pd.concat(contributions)[["scenario", "period", "variable", "factor", "contribution"]]
    )
    outputs.write_table(DRIVER_PATHS, pd.concat(paths)[["scenario", "period", "variable", "start", "path"]])
    outputs.write_table(DRIVER_COEFFICIENTS, fit.coefficient_summary())
    outputs.write_meta({"fit_sha256": fit_hash})
