"""プログラムのエントリポイント(コンポジションルート。README 3章 main.py)。

実行する段階をコマンドラインで受け取り、adapters の実装を組み立てて application の処理に渡す。
計算の中身は書かない。

    poetry run python program/main.py preprocess
    poetry run python program/main.py validate forecast
    poetry run python program/main.py validate --seed-spread
    poetry run python program/main.py validate --test-fits
    poetry run python program/main.py forecast --config 別の設定.toml
    poetry run python program/main.py forecast --drivers
    poetry run python program/main.py sensitivity --case shares_low --case elasticity_1.2
    poetry run python program/main.py fetch --refetch boj:PF02 --refetch esri_qe:gaku-jk

- 複数の段階を受け取ったときは、書いた順ではなく STAGES の順に実行する。
- 前の段階は自動では実行しない。前の段階の結果がなければ、それを読む処理がエラーにする。
- 全部の段階をまとめて実行する指定は設けない。fetch はネットにつなぎ、validate は MCMC を
  140回回すため、うっかり全部を走らせないようにする。
- run.toml は、どの段階を実行するときも最初に読んで確かめる。設定の誤りで途中で止まらないようにするため。
- API キーはリポジトリの根の .env から読み、取得の処理に引数で渡す。.env を読むのはここだけとする。
- 取得済みのものを取り直すのは、--refetch で取得先と取得するものを1つずつ指定したときだけとする。
- forecast は、--drivers を付けると推定をやり直さず、保存した推定の結果からシナリオの差の要因別分解の表だけを書く。
- sensitivity は、--case で場合の名前を指定するとその場合だけを回す。開発中に1つだけ回すためのもので、本番は
  指定せずにすべて回す。
"""

import argparse
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from adapters import sources, variables
from adapters.file_io import forecast as forecast_io
from adapters.file_io import scenarios as scenarios_io
from adapters.file_io import validate as validate_io
from adapters.file_io.processed import (
    MODEL,
    read_excluded,
    read_levels,
    read_model,
    read_seasonal,
    write_processed,
)
from adapters.file_io.results import write_csv, write_table
from adapters.isolated import in_fresh_process
from adapters.models.bayesian_var import LENGTH_FACTOR, TARGET_ACCEPTS, BayesianVAR
from adapters.models.random_walk import RandomWalk
from adapters.models.tax_elasticity import ols
from adapters.plots.bands import plot_bands, plot_intervals
from adapters.plots.timeseries import plot_panels
from adapters.tables.latex import write_latex
from adapters.transforms.model_form import dummy_series, log100
from adapters.transforms.seasonal import x13
from adapters.variables.treatment.industry_spending import science_amounts
from application import describe, fetch, forecast, preprocess, report, scenarios, sensitivity, validate
from application.ports import DataSource
from core.dummies import DUMMIES
from core.seed_spread import SEEDS
from run_config.load import DEFAULT_PATH, REPO_ROOT, McmcSettings, RunConfig, load

# 段階ごとの関数。RunConfig から必要な値だけを取り出して数や core の型に直し、
# adapters の部品と一緒に application の処理へ渡す。RunConfig そのものは内側へ渡さない。


def build_sources(raw_dir: Path) -> list[DataSource]:
    """取得先を組み立てる。API キーは .env から読み、引数で渡す(README 3章 main.py)。"""
    load_dotenv(REPO_ROOT / ".env")
    return sources.registered(raw_dir, estat_app_id=os.environ.get("ESTAT_APP_ID"))


def run_fetch(config: RunConfig, args: argparse.Namespace) -> None:
    refetch: dict[str, frozenset[str]] = {}
    for name, key in args.refetch:
        refetch[name] = refetch.get(name, frozenset()) | {key}
    fetch.run(build_sources(config.paths.raw), refetch)


def run_preprocess(config: RunConfig, args: argparse.Namespace) -> None:
    by_name = {source.name: source for source in build_sources(config.paths.raw)}
    preprocess.run(
        variables.registered(),
        by_name,
        seasonal_adjust=x13,
        log100=log100,
        dummy_series=dummy_series,
        write=lambda processed: write_processed(processed, config.paths.processed),
    )


def run_describe(config: RunConfig, args: argparse.Namespace) -> None:
    out = config.paths.results / "describe"
    describe.run(
        [plugin.spec for plugin in variables.registered()],
        levels=read_levels(config.paths.processed),
        model=read_model(config.paths.processed),
        seasonal=read_seasonal(config.paths.processed),
        excluded=read_excluded(config.paths.processed),
        plot=lambda name, levels, specs, spans: plot_panels(levels, specs, spans, out / f"{name}.pdf"),
        write_summary=lambda summary: write_csv(summary, out / "summary.csv", index_label="variable"),
        write_table=lambda t: write_latex(
            t.table, out / f"{t.name}.tex", t.decimals, t.lower_bounds, t.groups, t.widths, t.row_groups
        ),
    )


def _bvars(mcmc: McmcSettings) -> dict[validate.Setting, BayesianVAR]:
    """目標ごとに、基準の長さと、ウォームアップの回数と取り出す組の数を増やした長さの Bayesian VAR。"""
    return {
        validate.Setting(level, mcmc.tune * factor, mcmc.draws * factor): BayesianVAR(
            mcmc.chains, mcmc.draws * factor, mcmc.tune * factor, mcmc.seed, target_accept=level
        )
        for level in TARGET_ACCEPTS
        for factor in (1, LENGTH_FACTOR)
    }


def _validate_outputs(out: Path) -> validate.Outputs:
    return validate.Outputs(
        read_table=lambda name: validate_io.read_table(out, name),
        append_table=lambda name, rows: validate_io.append_table(out, name, rows),
        rewrite_table=lambda name, t: validate_io.rewrite_table(out, name, t),
        write_paths=lambda origin, paths: validate_io.write_paths(out, origin, paths),
        read_paths=lambda origin: validate_io.read_paths(out, origin),
        write_fit=lambda origin, ds: validate_io.write_fit(out, origin, ds),
        read_fit=lambda origin: validate_io.read_fit(out, origin),
        write_drivers=lambda name, t: validate_io.write_csv(out, name, t),
        write_selection=lambda t: validate_io.write_csv(out, validate_io.SELECTION, t),
        write_selected=lambda hp: validate_io.write_selected(out, hp),
        write_test_summary=lambda t: validate_io.write_csv(out, validate_io.TEST_SUMMARY, t),
    )


def run_validate(config: RunConfig, args: argparse.Namespace) -> None:
    out = config.paths.results / "validate"
    if args.restart:
        validate_io.clear(out)
    mcmc = config.mcmc_validate
    model_csv = config.paths.processed / MODEL
    model = read_model(config.paths.processed)
    specs = [plugin.spec for plugin in variables.registered()] + [d.spec for d in DUMMIES]
    # 目印は run.toml の基準の設定から作る。組を増やして推定し直した回の設定は diagnostics.csv に残る
    fingerprint = validate_io.fingerprint(model_csv, asdict(mcmc))
    execute = in_fresh_process(preload=["application.validate", "adapters.models.bayesian_var"])

    if args.seed_spread:
        # 種によるぶれ(7.4.3節)。種だけを替え、ほかの設定は本体の validate と同じにする
        seeds = []
        for seed in SEEDS:
            settings = replace(mcmc, seed=seed)
            seeds.append(
                validate.SeedRun(
                    seed=seed,
                    bvars=_bvars(settings),
                    random_walk=RandomWalk(n_draws=mcmc.chains * mcmc.draws, seed=seed),
                    fingerprint=validate_io.fingerprint(model_csv, asdict(settings)),
                    outputs=_validate_outputs(validate_io.seed_directory(out, seed)),
                )
            )
        spread_dir = out / validate_io.SEEDS
        validate.run_seed_spread(
            model,
            specs,
            original=_validate_outputs(out),
            original_seed=mcmc.seed,
            fingerprint=fingerprint,
            seeds=seeds,
            write_spread=lambda t: validate_io.write_csv(spread_dir, validate_io.SPREAD, t),
            write_check=lambda check: validate_io.write_check(out, check),
            report=print,
            execute=execute,
        )
        return

    if args.test_fits:
        # 外れの要因の確かめ(4章の5.)。推定の結果を保存する前に済ませたテスト期間の回を推定し直す
        validate.run_test_fits(
            model,
            specs,
            bvars=_bvars(mcmc),
            random_walk=RandomWalk(n_draws=mcmc.chains * mcmc.draws, seed=mcmc.seed),
            fingerprint=fingerprint,
            chosen=validate_io.read_selected(out),
            outputs=_validate_outputs(out),
            report=print,
            execute=execute,
        )
        return

    validate.run(
        model,
        specs,
        bvars=_bvars(mcmc),
        random_walk=RandomWalk(n_draws=mcmc.chains * mcmc.draws, seed=mcmc.seed),
        fingerprint=fingerprint,
        outputs=_validate_outputs(out),
        report=print,
        execute=execute,
    )


def run_scenarios(config: RunConfig, args: argparse.Namespace) -> None:
    out = config.paths.scenarios
    scenarios.run(
        variables.registered(),
        levels=read_levels(config.paths.processed),
        sources={source.name: source for source in build_sources(config.paths.raw)},
        ols=ols,
        interval=config.sensitivity.elasticity_interval,
        outputs=scenarios.Outputs(
            write_exogenous=lambda t: scenarios_io.write_exogenous(out, t),
            write_treatment=lambda t: scenarios_io.write_treatment(out, t),
            write_addon_annual=lambda t: scenarios_io.write_addon_annual(out, t),
            write_elasticity=lambda record: scenarios_io.write_tax_elasticity(out, record),
        ),
        report=print,
    )


def run_forecast(config: RunConfig, args: argparse.Namespace) -> None:
    out = config.paths.results / "forecast"
    mcmc = config.mcmc_forecast
    scenarios_dir = config.paths.scenarios
    if args.drivers:
        # シナリオの差の要因別分解(7.7節)。推定はやり直さず、保存した推定の結果を読み直す
        dataset, fit_hash = forecast_io.read_fit(out)
        drivers_dir = out / forecast_io.DRIVERS_DIR
        forecast.run_drivers(
            fit=BayesianVAR(mcmc.chains, mcmc.draws, mcmc.tune, mcmc.seed).restore(dataset),
            fit_hash=fit_hash,
            forecast_hash=forecast_io.read_meta(out)["fit_sha256"],
            specs=[plugin.spec for plugin in variables.registered()],
            levels=read_levels(config.paths.processed),
            exogenous=scenarios_io.read_exogenous(scenarios_dir),
            treatment=scenarios_io.read_treatment(scenarios_dir),
            elasticity_record=scenarios_io.read_tax_elasticity(scenarios_dir),
            sources={source.name: source for source in build_sources(config.paths.raw)},
            log100=log100,
            dummy_series=dummy_series,
            outputs=forecast.DriverOutputs(
                write_table=lambda name, t: forecast_io.write_driver_table(drivers_dir, name, t),
                write_meta=lambda meta: forecast_io.write_meta(drivers_dir, meta),
            ),
            report=print,
        )
        return
    inputs = {
        MODEL: config.paths.processed / MODEL,
        scenarios_io.TREATMENT: scenarios_dir / scenarios_io.TREATMENT,
        scenarios_io.EXOGENOUS: scenarios_dir / scenarios_io.EXOGENOUS,
        scenarios_io.TAX_ELASTICITY: scenarios_dir / scenarios_io.TAX_ELASTICITY,
    }
    forecast.run(
        model=read_model(config.paths.processed),
        specs=[plugin.spec for plugin in variables.registered()] + [d.spec for d in DUMMIES],
        levels=read_levels(config.paths.processed),
        hyperparams=validate_io.read_selected(config.paths.results / "validate"),
        bvars=_bvars(mcmc),
        exogenous=scenarios_io.read_exogenous(scenarios_dir),
        treatment=scenarios_io.read_treatment(scenarios_dir),
        elasticity_record=scenarios_io.read_tax_elasticity(scenarios_dir),
        sources={source.name: source for source in build_sources(config.paths.raw)},
        mcmc=asdict(mcmc),
        input_hashes={name: forecast_io.sha256(path) for name, path in inputs.items()},
        log100=log100,
        dummy_series=dummy_series,
        outputs=forecast.Outputs(
            write_fit=lambda ds: forecast_io.write_fit(out, ds),
            write_paths=lambda ds: forecast_io.write_paths(out, ds),
            write_summary=lambda t: forecast_io.write_summary(out, t),
            write_bounds=lambda t: forecast_io.write_bounds(out, t),
            write_meta=lambda meta: forecast_io.write_meta(out, meta),
        ),
        report=print,
    )


SCIENCE_BUDGET_YEAR = 2026
"""補正予算があった場合に当初予算へ倍率を掛ける年度(5章の感度分析の4.)。"""
THOUSAND_YEN_TO_TRILLION = 1e-9
"""千円を兆円にする倍率。"""


def run_sensitivity(config: RunConfig, args: argparse.Namespace) -> None:
    forecast_dir = config.paths.results / "forecast"
    out = config.paths.results / "sensitivity"
    mcmc = config.mcmc_forecast
    scenarios_dir = config.paths.scenarios
    inputs = {
        MODEL: config.paths.processed / MODEL,
        scenarios_io.TREATMENT: scenarios_dir / scenarios_io.TREATMENT,
        scenarios_io.EXOGENOUS: scenarios_dir / scenarios_io.EXOGENOUS,
        scenarios_io.TAX_ELASTICITY: scenarios_dir / scenarios_io.TAX_ELASTICITY,
    }
    dataset, fit_hash = forecast_io.read_fit(forecast_dir)
    fit = BayesianVAR(mcmc.chains, mcmc.draws, mcmc.tune, mcmc.seed).restore(dataset)
    source_map = {source.name: source for source in build_sources(config.paths.raw)}
    plugins = variables.registered()
    sensitivity.run(
        fit=fit,
        fit_hash=fit_hash,
        forecast_hash=forecast_io.read_meta(forecast_dir)["fit_sha256"],
        specs=[plugin.spec for plugin in plugins],
        plugins=plugins,
        levels=read_levels(config.paths.processed),
        sources=source_map,
        exogenous=scenarios_io.read_exogenous(scenarios_dir),
        treatment=scenarios_io.read_treatment(scenarios_dir),
        elasticity_record=scenarios_io.read_tax_elasticity(scenarios_dir),
        data=read_model(config.paths.processed),
        settings=_sensitivity_settings(config),
        science_budget=float(science_amounts(source_map)[SCIENCE_BUDGET_YEAR]) * THOUSAND_YEN_TO_TRILLION,
        input_hashes={name: forecast_io.sha256(path) for name, path in inputs.items()},
        log100=log100,
        dummy_series=dummy_series,
        outputs=sensitivity.Outputs(
            write_paths=lambda case, ds: forecast_io.write_paths(out / case, ds),
            write_summary=lambda case, t: forecast_io.write_summary(out / case, t),
            write_bounds=lambda case, t: forecast_io.write_bounds(out / case, t),
            write_treatment=lambda case, t: scenarios_io.write_treatment(out / case, t),
            write_addon_annual=lambda case, t: scenarios_io.write_addon_annual(out / case, t),
            write_meta=lambda case, meta: forecast_io.write_meta(out / case, meta),
            write_drivers=lambda case, name, t: forecast_io.write_driver_table(out / case, name, t),
        ),
        names=args.case,
        report=print,
    )


def _sensitivity_settings(config: RunConfig) -> sensitivity.Settings:
    s = config.sensitivity
    return sensitivity.Settings(
        shares_low=s.shares_low,
        shares_high=s.shares_high,
        first_weight=s.first_weight,
        last_weight=s.last_weight,
        supplementary_ratios=s.supplementary_ratios,
        reference_elasticities=s.reference_elasticities,
    )


JGB_RATES_SOURCE = "mof_jgb_rates"
"""フォワードレートに用いる国債金利情報の取得先(report)。"""


def _driver_tables(directory: Path) -> dict[str, pd.DataFrame] | None:
    """VARだけの差が大きくなる理由の確かめの表(var_only_debt だけが持つ)。1つもなければ None。"""
    if not any((directory / f"{name}.csv").exists() for name in sensitivity.DRIVER_TABLES):
        return None
    return {name: forecast_io.read_driver_table(directory, name) for name in sensitivity.DRIVER_TABLES}


def _forecast_driver_tables(directory: Path) -> dict[str, pd.DataFrame] | None:
    """シナリオの差の要因別分解の表(forecast --drivers)。なければ None(report.check が止める)。"""
    if not directory.exists():
        return None
    return {name: forecast_io.read_driver_table(directory, name) for name in forecast.DRIVER_TABLES}


def _forecast_driver_meta(directory: Path) -> dict | None:
    return forecast_io.read_meta(directory) if directory.exists() else None


def run_report(config: RunConfig, args: argparse.Namespace) -> None:
    results = config.paths.results
    validate_dir, forecast_dir, sensitivity_dir = results / "validate", results / "forecast", results / "sensitivity"
    out = results / "report"
    names = sensitivity.case_names(_sensitivity_settings(config))
    cases = {}
    for name in names:
        directory = sensitivity_dir / name
        if not directory.exists():
            continue  # report.check が、足りない場合として止める
        addon = directory / scenarios_io.ADDON_ANNUAL
        cases[name] = report.ProjectionResults(
            summary=forecast_io.read_summary(directory),
            bounds=forecast_io.read_bounds(directory),
            meta=forecast_io.read_meta(directory),
            addon_annual=scenarios_io.read_addon_annual(directory) if addon.exists() else None,
            drivers=_driver_tables(directory),
        )
    jgb_rates = next(s for s in build_sources(config.paths.raw) if s.name == JGB_RATES_SOURCE)

    def write(t: describe.Table) -> None:
        write_latex(t.table, out / f"{t.name}.tex", t.decimals, t.lower_bounds, t.groups, t.widths, t.row_groups)
        write_table(t.table, out / f"{t.name}.csv")

    report.run(
        [plugin.spec for plugin in variables.registered()],
        levels=read_levels(config.paths.processed),
        validate=report.ValidateResults(
            test_summary=validate_io.read_csv(validate_dir, validate_io.TEST_SUMMARY),
            selection=validate_io.read_csv(validate_dir, validate_io.SELECTION),
            selected=asdict(validate_io.read_selected(validate_dir)),
            scores=validate_io.read_table(validate_dir, validate.SCORES),
            quantiles=validate_io.read_table(validate_dir, validate.QUANTILE_FILE),
            diagnostics=validate_io.read_table(validate_dir, validate.DIAGNOSTICS),
            rejected_diagnostics=validate_io.read_table(validate_dir, validate.REJECTED_DIAGNOSTICS),
            check=validate_io.read_check(validate_dir),
            drivers=validate_io.read_csv(validate_dir, validate.DRIVERS),
            driver_paths=validate_io.read_csv(validate_dir, validate.DRIVER_PATHS),
            driver_coefficients=validate_io.read_csv(validate_dir, validate.DRIVER_COEFFICIENTS),
        ),
        elasticity_record=scenarios_io.read_tax_elasticity(config.paths.scenarios),
        forecast=report.ProjectionResults(
            summary=forecast_io.read_summary(forecast_dir),
            bounds=forecast_io.read_bounds(forecast_dir),
            meta=forecast_io.read_meta(forecast_dir),
            paths=forecast_io.read_paths(forecast_dir),
            addon_annual=scenarios_io.read_addon_annual(config.paths.scenarios),
            treatment=scenarios_io.read_treatment(config.paths.scenarios),
            drivers=_forecast_driver_tables(forecast_dir / forecast_io.DRIVERS_DIR),
            drivers_meta=_forecast_driver_meta(forecast_dir / forecast_io.DRIVERS_DIR),
        ),
        cases=cases,
        case_names=names,
        market_rates=jgb_rates.load("jgbcm_all"),
        outputs=report.Outputs(
            write_table=write,
            plot_bands=lambda f: plot_bands(f, out / f"{f.name}.pdf"),
            plot_intervals=lambda f: plot_intervals(f, out / f"{f.name}.pdf"),
        ),
        report=print,
    )


STAGES: dict[str, Callable[[RunConfig, argparse.Namespace], None]] = {
    "fetch": run_fetch,
    "preprocess": run_preprocess,
    "describe": run_describe,
    "validate": run_validate,
    "scenarios": run_scenarios,
    "forecast": run_forecast,
    "sensitivity": run_sensitivity,
    "report": run_report,
}
"""段階の名前と、それを組み立てて実行する関数。並びが実行の順になる。"""


def _refetch_item(text: str) -> tuple[str, str]:
    """`取得先:取得するもの` を2つに分ける。取得先だけの指定は受け付けない。"""
    name, sep, key = text.partition(":")
    if not sep or not name or not key:
        raise argparse.ArgumentTypeError(f"`取得先:取得するもの` の形で書くこと：{text}")
    return name, key


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="研究の段階を実行する(README 3章)。")
    parser.add_argument(
        "stages",
        nargs="+",
        choices=list(STAGES),
        metavar="stage",
        help=f"実行する段階({' / '.join(STAGES)})。複数を書くと、この順に並べ替えて実行する。",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_PATH,
        help="設定のファイル。省略すると run_config/run.toml を使う。",
    )
    parser.add_argument(
        "--refetch",
        type=_refetch_item,
        action="append",
        default=[],
        metavar="取得先:取得するもの",
        help="fetch で、取得済みのものを取り直す。1つずつ指定し、複数あるときは繰り返して書く。",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="validate で、これまでの結果を消して最初から回す。省略すると、済んだ推定を飛ばして続きから回す。",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="場合の名前",
        help="sensitivity で、その場合だけを回す(開発用)。複数あるときは繰り返して書く。本番は指定しない。",
    )
    parser.add_argument(
        "--seed-spread",
        action="store_true",
        help="validate で、本体の結果を使い、種だけを変えたときの点数のぶれを測る(仕様書7.4.3節)。",
    )
    parser.add_argument(
        "--drivers",
        action="store_true",
        help="forecast で、推定をやり直さず、保存した推定の結果からシナリオの差の要因別分解の表を書く"
        "(仕様書7.7節)。",
    )
    parser.add_argument(
        "--test-fits",
        action="store_true",
        help="validate で、推定の結果がないテスト期間の起点だけを同じ設定で推定し直して保存し、"
        "外れの要因の確かめの表を作る(仕様書4章の5.)。",
    )
    args = parser.parse_args(argv)
    if args.refetch and "fetch" not in args.stages:
        parser.error("--refetch は fetch の段階と一緒にだけ書ける")
    if args.restart and "validate" not in args.stages:
        parser.error("--restart は validate の段階と一緒にだけ書ける")
    if args.case and "sensitivity" not in args.stages:
        parser.error("--case は sensitivity の段階と一緒にだけ書ける")
    if args.seed_spread and "validate" not in args.stages:
        parser.error("--seed-spread は validate の段階と一緒にだけ書ける")
    if args.drivers and "forecast" not in args.stages:
        parser.error("--drivers は forecast の段階と一緒にだけ書ける")
    if args.test_fits and "validate" not in args.stages:
        parser.error("--test-fits は validate の段階と一緒にだけ書ける")
    if args.test_fits and (args.restart or args.seed_spread):
        parser.error("--test-fits は --restart・--seed-spread と一緒に書けない")
    if args.seed_spread and args.restart:
        parser.error("--seed-spread と --restart は一緒に書けない(--restart はもとの種の結果も消すため)")
    duplicated = sorted({s for s in args.stages if args.stages.count(s) > 1}, key=list(STAGES).index)
    if duplicated:
        parser.error(f"同じ段階が2回以上書かれている：{', '.join(duplicated)}")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load(args.config)
    for name, run in STAGES.items():
        if name in args.stages:
            run(config, args)


if __name__ == "__main__":
    main()
