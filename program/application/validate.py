"""validate 段階：ハイパーパラメータを選び、テスト期間の精度を求める(Research-Spec.md 4章)。

- 選定期間：起点ごとに、起点までのデータで推定し、起点の次の期から予測する。起点より後の外生変数
  (ダミー変数を含む)と処置変数には実績を入れる(4章の2.)。同じ起点でランダムウォークも予測する。
- 2段階で選ぶ(4章の4.)。2段階目の12通りのうち1段階目と重なる1通りは、推定をやり直さずに
  1段階目の結果を使う(推定1回を、候補と起点の組で見分けるため、重なる組はすでに済んでいる)。
- 発散があった回は、歩幅を合わせるときの目標(target_accept)を上げて、その回だけ推定し直す。
  発散がなくなった目標で R-hat か ESS が目安を満たさなければ、ウォームアップの回数と取り出す組の
  数を増やして、その回だけ推定し直す。推定し直す前の回は本体の表に入れず、rejected_scores.csv・
  rejected_quantiles.csv・rejected_diagnostics.csv に残す(7.4.3節「推定し直した影響の確かめ」
  の2つの確かめに使う)。
- 収束の目安を満たさない回(最後の目標でも発散が残る回、組を増やしても目安を満たさない回)が
  1つでもあれば、候補を比べる前に止める(7.4.3節)。
- テスト期間：選んだ候補で5つの起点から予測し、9変数すべての精度をまとめる(4章の5.)。
  起点ごとの推定の結果(fits/)を保存し、そこから外れの要因の確かめ(4章の5.)の表を作る。保存する前に
  済ませたテスト期間の結果には、run_test_fits で同じ設定のまま推定し直して推定の結果を足す。
- 種によるぶれ(run_seed_spread。7.4.3節「取り出す組の数の確かめ」)：本体の結果を読み、種だけを変えて
  一部の候補を選定期間で推定し直し、3つの確かめ(点数の差、選ぶ候補、取り出す組の数)を行う。
  測る候補を決める式と仕様書で決めた値は core の seed_spread.py にある。

推定1回(候補と起点の組)を終えるたびに、点数と収束の指標を書き足す。途中で止まっても、
用いたデータと MCMC の設定が同じ(目印が一致する)なら、済んだ回を飛ばして続きから回す。
目印は基準の設定から作り、目標を上げる順と組を増やした設定は入れない。どの回もまず最初の目標と
基準の長さで推定するため、済んだ回と食い違わない。どの設定で推定したかは、diagnostics.csv の
target_accept・tune・draws の列に残る。
点数の式は core の metrics.py にあり、ここでは回す手順と選び方を受け持つ。
書き出しの部品は実装が1つのため ports で宣言せず、main.py から Outputs として受け取る。
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import xarray as xr

from application.ports import Diagnostics, Forecaster
from core import metrics, seed_spread as spread
from core.hyperparams import Hyperparams, stage1_candidates, stage2_candidates
from core.period import quarters
from core.timeline import SELECTION_ORIGINS, TEST_HORIZON_GROUPS, TEST_ORIGINS, Origin
from core.variable_spec import Role, VariableSpec

SELECTION = "selection"
TEST = "test"
"""推定1回が属する期間(scores.csv などの period_kind の列)。"""

BVAR = "bvar"
RANDOM_WALK = "rw"
"""手法(scores.csv の method の列)。"""

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
"""予測分布の要約として残す分位点。経路そのものはテスト期間の分だけ保存する。"""

HYPERPARAM_COLUMNS = ("p", "q_g", "lam", "theta")
RUN_KEY = ("period_kind", *HYPERPARAM_COLUMNS, "origin")
"""推定1回を見分ける列。2段階目で1段階目と重なる候補は、同じ鍵になるため回し直さない。"""

SCORE_COLUMNS = (*RUN_KEY, "horizon", "variable", "method", "crps", "error", "covered", "fingerprint")
"""scores.csv(選定期間とテスト期間をまとめた1つの表)の列。error は中央値 − 実績。"""

SETTING_COLUMNS = ("target_accept", "tune", "draws")
"""推定1回の MCMC の設定の列。歩幅を合わせるときの目標、1本あたりのウォームアップの回数と取り出す組の数。"""

DIAGNOSTIC_COLUMNS = (
    *RUN_KEY,
    *SETTING_COLUMNS,
    "max_rhat",
    "min_ess_bulk",
    "min_ess_tail",
    "divergences",
    "max_depth_share",
    "seconds",
    "fingerprint",
)
"""diagnostics.csv と rejected_diagnostics.csv の列。収束の指標の列名は Diagnostics の欄の名前と同じにする。

target_accept・tune・draws は、その回を推定したときの MCMC の設定(Setting)。
"""

QUANTILE_COLUMNS = (*RUN_KEY, "horizon", "variable", *(f"q{round(q * 100):02d}" for q in QUANTILES))
"""quantiles.csv の列。値はモデルに入れる形(自然対数の100倍か水準)のまま。"""

REJECTED_SCORE_COLUMNS = (*RUN_KEY, *SETTING_COLUMNS, *SCORE_COLUMNS[len(RUN_KEY) :])
REJECTED_QUANTILE_COLUMNS = (*RUN_KEY, *SETTING_COLUMNS, *QUANTILE_COLUMNS[len(RUN_KEY) :])
"""rejected_scores.csv・rejected_quantiles.csv の列。同じ回を2つの設定で推定し直すこともあるため、
設定の列で見分ける。"""


SCORES = "scores.csv"
DIAGNOSTICS = "diagnostics.csv"
QUANTILE_FILE = "quantiles.csv"
REJECTED_SCORES = "rejected_scores.csv"
REJECTED_QUANTILES = "rejected_quantiles.csv"
REJECTED_DIAGNOSTICS = "rejected_diagnostics.csv"
TABLE_COLUMNS = {
    SCORES: SCORE_COLUMNS,
    DIAGNOSTICS: DIAGNOSTIC_COLUMNS,
    QUANTILE_FILE: QUANTILE_COLUMNS,
    REJECTED_SCORES: REJECTED_SCORE_COLUMNS,
    REJECTED_QUANTILES: REJECTED_QUANTILE_COLUMNS,
    REJECTED_DIAGNOSTICS: DIAGNOSTIC_COLUMNS,
}
"""推定1回ごとに行を書き足す表と、その列。"""

DRIVERS = "drivers.csv"
DRIVER_PATHS = "driver_paths.csv"
DRIVER_COEFFICIENTS = "driver_coefficients.csv"
DRIVER_TABLES = (DRIVERS, DRIVER_PATHS, DRIVER_COEFFICIENTS)
"""外れの要因の確かめ(4章の5.)の表。テスト期間の起点ごとの推定の結果から作る。

- drivers.csv：origin, period, variable, factor, contribution。将来の誤差を0にした経路の、各期の変化の要因ごとの
  内訳(FittedModel.decompose)。
- driver_paths.csv：origin, period, variable, start, path, actual。起点の値、誤差を0にした経路、実績。
- driver_coefficients.csv：origin, equation, factor, mean, q05, q95(FittedModel.coefficient_summary)。
"""


@dataclass(frozen=True)
class Outputs:
    """validate の結果の読み書き。main.py が file_io の部品から作る。

    Attributes:
        read_table: これまでに書き足した表(TABLE_COLUMNS の名前。なければ列だけの空の表)。
        append_table: 表に行を書き足す(名前, 行)。
        rewrite_table: 表を書き直す(名前, 表)。書いている途中で止まった回の行を除くとき。
        write_paths: テスト期間の起点の経路を保存する(起点、経路)。
        read_paths: write_paths で保存した経路を読む(起点)。
        write_fit: テスト期間の起点の推定の結果を保存する(起点、FittedModel.to_dataset)。
        read_fit: write_fit で保存した推定の結果を読む(起点)。なければ None。
        write_drivers: 外れの要因の確かめの表を書く(DRIVER_TABLES の名前, 表)。
        write_selection: 候補ごとの点数(selection.csv)。
        write_selected: 選んだハイパーパラメータ(selected.json)。
        write_test_summary: テスト期間の精度のまとめ(test_summary.csv)。
    """

    read_table: Callable[[str], pd.DataFrame]
    append_table: Callable[[str, pd.DataFrame], None]
    rewrite_table: Callable[[str, pd.DataFrame], None]
    write_paths: Callable[[pd.Period, xr.DataArray], None]
    read_paths: Callable[[pd.Period], xr.DataArray]
    write_fit: Callable[[pd.Period, xr.Dataset], None]
    read_fit: Callable[[pd.Period], xr.Dataset | None]
    write_drivers: Callable[[str, pd.DataFrame], None]
    write_selection: Callable[[pd.DataFrame], None]
    write_selected: Callable[[Hyperparams], None]
    write_test_summary: Callable[[pd.DataFrame], None]


@dataclass(frozen=True)
class Setting:
    """推定1回の MCMC の設定(7.4.3節「目安を満たさないとき」)。

    Attributes:
        target_accept: 歩幅を合わせるときの目標。
        tune: 1本あたりのウォームアップの回数。
        draws: 1本あたりに取り出す組の数。
    """

    target_accept: float
    tune: int
    draws: int

    def describe(self) -> str:
        return f"target_accept={self.target_accept}, tune={self.tune}, draws={self.draws}"


class NotConvergedError(RuntimeError):
    """収束の目安を満たさない回があり、候補を比べられない(7.4.3節「目安を満たさないとき」)。"""


def run(
    model: pd.DataFrame,
    specs: Sequence[VariableSpec],
    bvars: Mapping[Setting, Forecaster],
    random_walk: Forecaster,
    fingerprint: str,
    outputs: Outputs,
    report: Callable[[str], None] = lambda message: None,
    execute: Callable[..., tuple] = lambda fn, *args: fn(*args),
) -> Hyperparams:
    """選定期間で候補を選び、テスト期間の精度をまとめる。

    Args:
        model: model.csv の表(全期間、ダミー変数を含む)。
        specs: model の列の性質(ダミー変数を含む)。
        bvars: MCMC の設定ごとの Bayesian VAR。目標(target_accept)ごとに、基準の長さと、
            ウォームアップの回数と取り出す組の数を増やした長さの2つを置く。どの回も最初の目標の
            基準の長さで推定し、発散があれば次の目標で、発散がなくなった目標で R-hat か ESS が
            目安を満たさなければ同じ目標の長いほうで推定し直す(7.4.3節)。
        random_walk: 比べる相手のランダムウォーク。
        fingerprint: 用いたデータと MCMC の基準の設定の目印。これまでの結果の目印と食い違えばエラーにする。
        outputs: 結果の読み書き。
        report: 進み具合を知らせる(main.py は print を渡す)。
        execute: 推定1回(evaluate_once)を実行する関数。execute(fn, *args) が fn(*args) の値を返す。
            main.py は、推定1回ごとに使い捨ての別プロセスで実行する関数を渡す。推定のたびに
            コンパイルしたモデルのコードが解放されずにたまり、145回ではメモリが足りなくなるため
            (2026年11月22日に確認。1回ごとに20〜95MB 増えた)。省略すると、その場で実行する。

    Returns:
        選んだハイパーパラメータ。
    """
    runner = _Runner(model, specs, bvars, random_walk, fingerprint, outputs, report, execute)

    first = runner.select(stage1_candidates(), "1段階目")
    chosen = runner.select(stage2_candidates(first), "2段階目")
    outputs.write_selection(pd.DataFrame(runner.selection_rows))
    outputs.write_selected(chosen)

    for origin in TEST_ORIGINS:
        runner.ensure(TEST, chosen, origin)
    runner.check_converged(TEST, [chosen], TEST_ORIGINS)
    outputs.write_test_summary(test_summary(runner.scores, chosen, runner.endogenous))
    write_drivers(model, specs, _any(bvars), outputs)
    return chosen


def run_test_fits(
    model: pd.DataFrame,
    specs: Sequence[VariableSpec],
    bvars: Mapping[Setting, Forecaster],
    random_walk: Forecaster,
    fingerprint: str,
    chosen: Hyperparams,
    outputs: Outputs,
    report: Callable[[str], None] = lambda message: None,
    execute: Callable[..., tuple] = lambda fn, *args: fn(*args),
) -> None:
    """推定の結果を保存する前に済ませたテスト期間の回を、同じ設定のまま推定し直して推定の結果を足し、
    外れの要因の確かめの表を作る(validate --test-fits)。

    推定し直すのは、推定の結果(fits/)がない起点だけ。diagnostics.csv に残る、その回を本体の表に書いたときの
    MCMC の設定で推定する。種も同じため、経路は保存済みの経路と一致するはずであり、1つでも食い違えば止める
    (別の推定の結果から要因を求めることになるため)。

    Args:
        chosen: 選んだハイパーパラメータ(selected.json)。
        ほかは run と同じ。
    """
    runner = _Runner(model, specs, bvars, random_walk, fingerprint, outputs, report, execute)
    for origin in TEST_ORIGINS:
        key = _key(TEST, chosen, origin.origin)
        if key not in runner.done:
            raise RuntimeError(f"{key} がまだ済んでいない。先に validate 段階を実行すること。")
        if outputs.read_fit(origin.origin) is not None:
            continue
        row = runner.diagnostics[[k == key for k in _keys(runner.diagnostics)]].iloc[0]
        setting = Setting(float(row["target_accept"]), int(row["tune"]), int(row["draws"]))
        _, _, _, paths, fit, label = runner._estimate(TEST, chosen, origin, setting)
        stored = outputs.read_paths(origin.origin)
        if not np.array_equal(stored.to_numpy(), paths.to_numpy()):
            raise RuntimeError(
                f"{label}：推定し直した経路が、保存済みの経路と食い違う"
                f"(差の絶対値の最大 {float(np.abs(stored.to_numpy() - paths.to_numpy()).max()):.3g})"
            )
        outputs.write_fit(origin.origin, fit)
        report(f"{label}。経路が保存済みのものと一致したため、推定の結果を保存した")
    write_drivers(model, specs, _any(bvars), outputs)


def write_drivers(
    model: pd.DataFrame, specs: Sequence[VariableSpec], bvar: Forecaster, outputs: Outputs
) -> None:
    """テスト期間の起点ごとの推定の結果から、外れの要因の確かめの表(DRIVER_TABLES)を作る(4章の5.)。

    起点より後の外生変数と処置変数には、検証と同じく実績を入れる。
    """
    endogenous = [s.name for s in specs if s.role is Role.ENDOGENOUS]
    given = [s.name for s in specs if s.role is not Role.ENDOGENOUS]
    drivers, paths, coefficients = [], [], []
    for origin in TEST_ORIGINS:
        dataset = outputs.read_fit(origin.origin)
        if dataset is None:
            raise FileNotFoundError(
                f"テスト期間の起点 {origin.origin} の推定の結果がない。validate --test-fits で作ること。"
            )
        fit = bvar.restore(dataset)
        periods = quarters(origin.origin + 1, origin.origin + origin.horizons[-1])
        name = str(origin.origin)
        result = fit.decompose({name: model.loc[periods, given]})[name]
        drivers.append(
            result["contribution"].to_dataframe().reset_index().assign(origin=name)
        )
        actual = model.loc[periods, endogenous]
        actual.index = [str(q) for q in periods]
        paths.append(
            result["path"].to_dataframe().reset_index().assign(
                origin=name,
                start=lambda t: t["variable"].map(result["start"].to_series()),
                actual=lambda t: [actual.loc[p, v] for p, v in zip(t["period"], t["variable"])],
            )
        )
        coefficients.append(fit.coefficient_summary().assign(origin=name))
    outputs.write_drivers(
        DRIVERS, pd.concat(drivers)[["origin", "period", "variable", "factor", "contribution"]]
    )
    outputs.write_drivers(
        DRIVER_PATHS, pd.concat(paths)[["origin", "period", "variable", "start", "path", "actual"]]
    )
    outputs.write_drivers(
        DRIVER_COEFFICIENTS,
        pd.concat(coefficients)[["origin", "equation", "factor", "mean", "q05", "q95"]],
    )


def _any(bvars: Mapping[Setting, Forecaster]) -> Forecaster:
    """推定の結果を読み直すための Bayesian VAR(restore は MCMC の設定によらない)。"""
    return next(iter(bvars.values()))


class _Runner:
    """推定1回ずつを回し、済んだ回を飛ばす。"""

    def __init__(
        self,
        model: pd.DataFrame,
        specs: Sequence[VariableSpec],
        bvars: Mapping[Setting, Forecaster],
        random_walk: Forecaster,
        fingerprint: str,
        outputs: Outputs,
        report: Callable[[str], None],
        execute: Callable[..., tuple],
    ) -> None:
        missing = [s.name for s in specs if s.name not in model.columns]
        if missing:
            raise ValueError(f"model に、宣言した変数の列がない：{missing}")
        self.lengths = setting_lengths(bvars)
        self.model = model
        self.specs = list(specs)
        self.endogenous = [s.name for s in specs if s.role is Role.ENDOGENOUS]
        self.targets = [s.name for s in specs if s.is_target]
        self.bvars = dict(bvars)
        self.random_walk = random_walk
        self.fingerprint = fingerprint
        self.outputs = outputs
        self.report = report
        self.execute = execute
        self._check_fingerprints()
        self.diagnostics = outputs.read_table(DIAGNOSTICS)
        self.scores = self._drop_unfinished(SCORES, set(_keys(self.diagnostics)))
        self._drop_unfinished(QUANTILE_FILE, set(_keys(self.diagnostics)))
        rejected = outputs.read_table(REJECTED_DIAGNOSTICS)
        self._drop_unfinished(REJECTED_SCORES, set(_attempt_keys(rejected)))
        self._drop_unfinished(REJECTED_QUANTILES, set(_attempt_keys(rejected)))
        self.done = set(_keys(self.diagnostics))
        self.rejected: dict[tuple, dict[Setting, Diagnostics]] = {}
        for (key, setting), row in zip(_attempt_keys(rejected), rejected.itertuples(index=False)):
            self.rejected.setdefault(key, {})[setting] = _as_diagnostics(row)
        self.selection_rows: list[dict] = []
        if self.done:
            self.report(f"これまでの結果から再開する(済んだ推定 {len(self.done)} 回)")

    def _check_fingerprints(self) -> None:
        """これまでの結果に、目印が今と違う行があれば止める(目印の列がない quantiles.csv は除く)。"""
        for name in (name for name, columns in TABLE_COLUMNS.items() if "fingerprint" in columns):
            table = self.outputs.read_table(name)
            others = sorted(set(table["fingerprint"]) - {self.fingerprint}) if len(table) else []
            if others:
                raise ValueError(
                    f"{name} に、用いたデータか MCMC の設定が違う結果がある(目印 {others})。"
                    "最初からやり直すには --restart を付けて実行すること。"
                )

    def _drop_unfinished(self, name: str, finished: set[tuple]) -> pd.DataFrame:
        """収束の指標の行がない回(書いている途中で止まった回)の行を除いて、表を返す。

        推定1回分は、収束の指標の行を最後に書く。その行がある回だけを済んだ回とし、ほかの行は
        回し直すために除く。推定し直す前の回の表は、設定まで含めて rejected_diagnostics.csv と突き合わせる。
        """
        table = self.outputs.read_table(name)
        keys = _attempt_keys(table) if name in (REJECTED_SCORES, REJECTED_QUANTILES) else _keys(table)
        keep = pd.Series([key in finished for key in keys], index=table.index, dtype=bool)
        if not keep.all():
            table = table[keep]
            self.outputs.rewrite_table(name, table)
        return table.reset_index(drop=True)

    def select(self, candidates: Sequence[Hyperparams], label: str) -> Hyperparams:
        """候補をすべての起点で推定し、収束を確かめてから、点数が最も小さい候補を返す。"""
        for hp in candidates:
            for origin in SELECTION_ORIGINS:
                self.ensure(SELECTION, hp, origin)
        self.check_converged(SELECTION, candidates, SELECTION_ORIGINS)
        rows = []
        for hp in candidates:
            relative_crps = {
                name: _relative_crps(self.scores, SELECTION, hp, name) for name in self.targets
            }
            score = metrics.candidate_score(relative_crps, self.targets)
            rows.append({"stage": label, **asdict(hp), **relative_crps, "score": score})
        best = min(range(len(rows)), key=lambda i: rows[i]["score"])
        for i, row in enumerate(rows):
            row["chosen"] = i == best
        self.selection_rows.extend(rows)
        self.report(f"{label}：{_describe(candidates[best])} を選んだ(点数 {rows[best]['score']:.4f})")
        return candidates[best]

    def ensure(self, kind: str, hp: Hyperparams, origin: Origin) -> None:
        """推定1回を、済んでいなければ行う。目安を満たさなければ、設定を変えて推定し直す(7.4.3節)。

        目標ごとに、まず基準の長さで推定する。発散があれば次の目標へ進む。発散がなく R-hat か ESS が
        目安を満たさなければ、同じ目標の長いほうで推定し直す。推定し直す前の回は rejected_scores.csv・
        rejected_quantiles.csv・rejected_diagnostics.csv に書き、本体の表には書かない。最後の目標の
        基準の長さで発散が残った回と、長いほうで推定した回は、目安を満たさなくても本体の表に書く
        (check_converged で止まる)。
        """
        key = _key(kind, hp, origin.origin)
        if key in self.done:
            return
        tried = self.rejected.get(key, {})
        levels = list(self.lengths)
        for level in levels:
            base, longer = self.lengths[level]
            diagnostics = tried.get(base)
            if diagnostics is None:
                result = self._estimate(kind, hp, origin, base)
                diagnostics = _as_diagnostics(result[1].iloc[0])
                if diagnostics.converged or (diagnostics.divergences > 0 and level == levels[-1]):
                    self._keep(kind, origin, base, result)
                    return
                reason = (
                    f"発散 {diagnostics.divergences} 回のため、目標を上げて"
                    if diagnostics.divergences > 0
                    else "R-hat か ESS が目安を満たさないため、組を増やして"
                )
                self._reject(base, result, reason)
            if diagnostics.divergences > 0:
                continue
            if longer in tried:
                raise RuntimeError(f"{key} は、{longer.describe()} でも推定し直す前の回として記録されている")
            self._keep(kind, origin, longer, self._estimate(kind, hp, origin, longer))
            return
        raise RuntimeError(f"{key} は、どの目標でも推定し直す前の回として記録されている")

    def _estimate(self, kind: str, hp: Hyperparams, origin: Origin, setting: Setting) -> tuple:
        """1つの設定で推定1回を行い、(点数, 収束の指標, 分位点, 経路, 推定の結果, 表示の名前)を返す。"""
        start = time.perf_counter()
        scores, diagnostics, quantiles, paths, fit = self.execute(
            evaluate_once,
            self.model,
            self.specs,
            self.bvars[setting],
            self.random_walk,
            self.fingerprint,
            kind,
            hp,
            origin,
        )
        seconds = time.perf_counter() - start
        diagnostics = diagnostics.assign(**asdict(setting), seconds=seconds)[list(DIAGNOSTIC_COLUMNS)]
        label = f"{kind} {_describe(hp)} 起点 {origin.origin}({setting.describe()})：{seconds:.0f}秒"
        return scores, diagnostics, quantiles, paths, fit, label

    def _reject(self, setting: Setting, result: tuple, reason: str) -> None:
        """推定し直す前の回として書く。収束の指標の行を最後に書く(その行がある回だけを、再開のときに済んだ回とみなす)。"""
        scores, diagnostics, quantiles, _, _, label = result
        columns = asdict(setting)
        self.outputs.append_table(REJECTED_SCORES, scores.assign(**columns)[list(REJECTED_SCORE_COLUMNS)])
        self.outputs.append_table(
            REJECTED_QUANTILES, quantiles.assign(**columns)[list(REJECTED_QUANTILE_COLUMNS)]
        )
        self.outputs.append_table(REJECTED_DIAGNOSTICS, diagnostics)
        key = _keys(diagnostics)[0]
        self.rejected.setdefault(key, {})[setting] = _as_diagnostics(diagnostics.iloc[0])
        self.report(f"{label}。{reason}推定し直す")

    def _keep(self, kind: str, origin: Origin, setting: Setting, result: tuple) -> None:
        """本体の表に書き、済んだ回にする。"""
        scores, diagnostics, quantiles, paths, fit, label = result
        if kind == TEST:
            # 経路と推定の結果を先に書く(収束の指標の行を最後に書き、その行がある回だけを済んだ回とするため)
            self.outputs.write_paths(origin.origin, paths)
            self.outputs.write_fit(origin.origin, fit)
        self.outputs.append_table(SCORES, scores)
        self.outputs.append_table(QUANTILE_FILE, quantiles)
        self.outputs.append_table(DIAGNOSTICS, diagnostics)
        self.scores = pd.concat([self.scores, scores], ignore_index=True)
        self.diagnostics = pd.concat([self.diagnostics, diagnostics], ignore_index=True)
        self.done.add(_keys(diagnostics)[0])
        self.report(label)

    def check_converged(
        self, kind: str, candidates: Sequence[Hyperparams], origins: Sequence[Origin]
    ) -> None:
        """候補と起点のすべての回が、収束の目安を満たすかを確かめる。"""
        wanted = {_key(kind, hp, o.origin) for hp in candidates for o in origins}
        rows = self.diagnostics[[key in wanted for key in _keys(self.diagnostics)]]
        failed = [
            key
            for key, row in zip(_keys(rows), rows.itertuples(index=False))
            if not _as_diagnostics(row).converged
        ]
        if failed:
            listed = "\n".join(f"  {key}" for key in failed)
            raise NotConvergedError(
                f"収束の目安を満たさない回がある({len(failed)}回)。候補を比べる前に止める。\n{listed}"
            )


# ---------------------------------------------------------------------------
# 種によるぶれ(7.4.3節「取り出す組の数の確かめ」「種によるぶれの測り方」「推定し直した影響の確かめ」)
# ---------------------------------------------------------------------------

STAGES = ("1段階目", "2段階目")
"""段階の名前(selection.csv の stage の列と同じ)。"""

RANK = "rank"
SCORE_DIFF = "score_diff"
"""種によるぶれを測る目的(check.json の purposes)。順位が入れ替わりうる候補と、「点数の差」のための候補。"""

NO_RERUN = "no_rerun"
DIVERGENCE_ONLY = "divergence_only"
"""推定し直す前の結果の2通り(check.json の case)。推定し直さなかった場合と、発散の扱いだけ行った場合。"""


@dataclass(frozen=True)
class SeedRun:
    """種によるぶれを測るときの、1つの種の部品。main.py が種だけを替えて組み立てる。

    Attributes:
        seed: 乱数の種。
        bvars: run の bvars と同じ形の、この種の Bayesian VAR。
        random_walk: この種のランダムウォーク。
        fingerprint: 用いたデータと、この種の MCMC の基準の設定の目印。
        outputs: この種の結果の読み書き(種ごとのディレクトリ)。
    """

    seed: int
    bvars: Mapping[Setting, Forecaster]
    random_walk: Forecaster
    fingerprint: str
    outputs: Outputs


def run_seed_spread(
    model: pd.DataFrame,
    specs: Sequence[VariableSpec],
    original: Outputs,
    original_seed: int,
    fingerprint: str,
    seeds: Sequence[SeedRun],
    write_spread: Callable[[pd.DataFrame], None],
    write_check: Callable[[dict], None],
    report: Callable[[str], None] = lambda message: None,
    execute: Callable[..., tuple] = lambda fn, *args: fn(*args),
) -> dict:
    """種だけを変えて候補を推定し直し、7.4.3節の3つの確かめを行う。

    1回目は、各段階のもとの種での1位と2位と、選定期間に推定し直した回を含む候補を測る。2回目は、
    1回目の幅から測り足す候補を決めて測る(測り足すのは1回だけ)。推定1回の手順(目安を満たさない
    回を推定し直すこと、それでも満たさなければ止めること)は run と同じ。

    Args:
        model, specs: run と同じ。
        original: もとの種の結果(results/validate/)の読み書き。読むだけで書かない。
        original_seed: もとの種(run.toml の [mcmc.validate] の seed)。
        fingerprint: もとの種の目印。もとの結果の目印と食い違えばエラーにする。
        seeds: ぶれを測る種ごとの部品(core.seed_spread.SEEDS の順)。
        write_spread: 候補 × 種の点数(spread.csv)を書く。
        write_check: 確かめの結果(check.json)を書く。
        report, execute: run と同じ。

    Returns:
        確かめの結果(check.json に書くもの)。
    """
    targets = [s.name for s in specs if s.is_target]
    scores = _original_table(original, SCORES, fingerprint)
    diagnostics = _original_table(original, DIAGNOSTICS, fingerprint)
    rejected = _original_table(original, REJECTED_SCORES, fingerprint)
    rejected_diagnostics = _original_table(original, REJECTED_DIAGNOSTICS, fingerprint)
    stages = _stage_candidates(scores, diagnostics, targets)
    by_key = {
        _key(SELECTION, hp, o.origin): hp for c in stages.values() for hp in c for o in SELECTION_ORIGINS
    }
    original_scores = {hp: _score(scores, hp, targets) for c in stages.values() for hp in c}

    rerun = {by_key[key] for key in _keys(rejected_diagnostics) if key[0] == SELECTION}
    measured = {hp: {original_seed: score} for hp, score in original_scores.items()}
    runners = {
        run.seed: _Runner(
            model,
            specs,
            run.bvars,
            run.random_walk,
            run.fingerprint,
            run.outputs,
            lambda message, seed=run.seed: report(f"種 {seed}：{message}"),
            execute,
        )
        for run in seeds
    }

    def measure(candidates: Sequence[Hyperparams]) -> None:
        for seed, runner in runners.items():
            for hp in candidates:
                for origin in SELECTION_ORIGINS:
                    runner.ensure(SELECTION, hp, origin)
            runner.check_converged(SELECTION, candidates, SELECTION_ORIGINS)
            for hp in candidates:
                measured[hp][seed] = _score(runner.scores, hp, targets)

    purposes: dict[Hyperparams, list[str]] = {}
    rounds: dict[Hyperparams, int] = {}

    def mark(hp: Hyperparams, purpose: str, round_: int) -> None:
        if purpose not in purposes.setdefault(hp, []):
            purposes[hp].append(purpose)
        rounds.setdefault(hp, round_)

    leaders = {label: spread.top_two({hp: original_scores[hp] for hp in c}) for label, c in stages.items()}
    for label, pair in leaders.items():
        for hp in pair:
            mark(hp, f"{RANK}:{label}", 1)
    for hp in sorted(rerun, key=lambda hp: original_scores[hp]):
        mark(hp, SCORE_DIFF, 1)
    report(f"1回目：{len(rounds)} 候補 × {len(runners)} 種を測る")
    measure(list(rounds))

    def width(hp: Hyperparams) -> float:
        return spread.width(list(measured[hp].values()))

    limits = {label: spread.threshold([width(hp) for hp in pair]) for label, pair in leaders.items()}
    added = []
    for label, c in stages.items():
        for hp in spread.additions({hp: original_scores[hp] for hp in c}, limits[label]):
            if hp not in rounds:
                added.append(hp)
            mark(hp, f"{RANK}:{label}", 2)
    report(f"2回目：{len(added)} 候補を測り足す")
    if added:
        measure(added)

    cases = _before_cases(scores, diagnostics, rejected_diagnostics, rejected)
    seed_cases = {run.seed: _seed_before_cases(run.outputs) for run in seeds}
    check = _seed_check(
        stages, original_scores, measured, purposes, rounds, limits, cases, seed_cases, targets, original_seed
    )
    all_seeds = [original_seed, *runners]
    write_spread(
        pd.DataFrame(
            [
                {**asdict(hp), "seed": seed, "score": measured[hp][seed]}
                for hp in rounds
                for seed in all_seeds
            ]
        )
    )
    write_check(check)
    report("やり直しが要る" if check["redo"] else "やり直しは要らない")
    return check


def _original_table(original: Outputs, name: str, fingerprint: str) -> pd.DataFrame:
    """もとの種の表を読む。目印が今と違えば止める(データか MCMC の設定が変わった後の結果は使えない)。"""
    table = original.read_table(name)
    others = sorted(set(table["fingerprint"]) - {fingerprint}) if len(table) else []
    if others:
        raise ValueError(f"もとの結果の {name} の目印 {others} が今と違う。先に validate を回し直すこと。")
    return table


def _stage_candidates(
    scores: pd.DataFrame, diagnostics: pd.DataFrame, targets: Sequence[str]
) -> dict[str, tuple[Hyperparams, ...]]:
    """段階ごとの候補。2段階目は、もとの種の点数で1段階目に選んだ候補から作る。もとの結果がそろっていなければ止める。"""
    first = stage1_candidates()
    _require_done(diagnostics, first)
    second = stage2_candidates(spread.best({hp: _score(scores, hp, targets) for hp in first}))
    _require_done(diagnostics, second)
    return dict(zip(STAGES, (first, second)))


def _require_done(diagnostics: pd.DataFrame, candidates: Sequence[Hyperparams]) -> None:
    done = set(_keys(diagnostics))
    missing = [
        _key(SELECTION, hp, o.origin)
        for hp in candidates
        for o in SELECTION_ORIGINS
        if _key(SELECTION, hp, o.origin) not in done
    ]
    if missing:
        raise ValueError(
            f"もとの種の validate が済んでいない回がある({len(missing)}回)。先に validate を回すこと。"
        )


def _score(scores: pd.DataFrame, hp: Hyperparams, targets: Sequence[str]) -> float:
    """選定期間の、1つの候補の点数(4章の4.の「選ぶ基準」)。"""
    relative_crps = {name: _relative_crps(scores, SELECTION, hp, name) for name in targets}
    return metrics.candidate_score(relative_crps, targets)


def _before_cases(
    scores: pd.DataFrame,
    diagnostics: pd.DataFrame,
    rejected_diagnostics: pd.DataFrame,
    rejected_scores: pd.DataFrame,
) -> dict[str, tuple[pd.DataFrame, set[tuple]] | None]:
    """推定し直す前の結果の2通り(7.4.3節「推定し直した影響の確かめ」)。(置き換えた点数の表, 置き換えた回の鍵)を返す。

    - 推定し直さなかった場合：推定し直したすべての回を、最初の設定(最も低い目標の、基準の長さ)の回に置き換える。
    - 発散の扱いだけ行った場合：長くして推定し直したすべての回を、最後の目標(発散がなくなった目標)の
      基準の長さの回に置き換える。発散の扱いと長くする扱いの両方を行った回がなければ None(確かめない)。
    目標を上げる途中で発散が残った回は、どちらにも用いない。
    """
    final = dict(zip(_keys(diagnostics), _attempt_keys(diagnostics)))
    attempts: dict[tuple, list[Setting]] = {}
    for key, setting in _attempt_keys(rejected_diagnostics):
        attempts.setdefault(key, []).append(setting)
    first = {key: min(tried, key=lambda s: (s.target_accept, s.draws)) for key, tried in attempts.items()}
    lengthened = {
        key: next(s for s in tried if s.target_accept == final[key][1].target_accept)
        for key, tried in attempts.items()
        if any(s.target_accept == final[key][1].target_accept for s in tried)
    }
    both = any(first[key].target_accept < setting.target_accept for key, setting in lengthened.items())
    return {
        NO_RERUN: (_replace_runs(scores, rejected_scores, first), set(first)),
        DIVERGENCE_ONLY: (
            (_replace_runs(scores, rejected_scores, lengthened), set(lengthened)) if both else None
        ),
    }


def _seed_before_cases(outputs: Outputs) -> dict[str, tuple[pd.DataFrame, set[tuple]] | None]:
    """ぶれを測る種の、推定し直す前の結果の2通り(7.4.3節「種によるぶれの測り方」)。作り方は _before_cases と同じ。"""
    return _before_cases(
        outputs.read_table(SCORES),
        outputs.read_table(DIAGNOSTICS),
        outputs.read_table(REJECTED_DIAGNOSTICS),
        outputs.read_table(REJECTED_SCORES),
    )


def _replace_runs(
    scores: pd.DataFrame, rejected_scores: pd.DataFrame, settings: Mapping[tuple, Setting]
) -> pd.DataFrame:
    """回ごとに、指定した設定の推定し直す前の回の点数に置き換えた表。"""
    if not settings:
        return scores
    pick = rejected_scores[[settings.get(key) == s for key, s in _attempt_keys(rejected_scores)]]
    kept = scores[[key not in settings for key in _keys(scores)]]
    return pd.concat([kept, pick[list(SCORE_COLUMNS)]], ignore_index=True)


def _seed_check(
    stages: Mapping[str, Sequence[Hyperparams]],
    original_scores: Mapping[Hyperparams, float],
    measured: Mapping[Hyperparams, Mapping[int, float]],
    purposes: Mapping[Hyperparams, Sequence[str]],
    rounds: Mapping[Hyperparams, int],
    limits: Mapping[str, float],
    cases: Mapping[str, tuple[pd.DataFrame, set[tuple]] | None],
    seed_cases: Mapping[int, Mapping[str, tuple[pd.DataFrame, set[tuple]] | None]],
    targets: Sequence[str],
    original_seed: int,
) -> dict:
    """3つの確かめ(点数の差、選ぶ候補、取り出す組の数)の結果をまとめる。

    ぶれを測る種で推定し直した回は、確かめにはかけず、推定し直す前と後の点数の差を seed_reruns に
    並べるだけにする(7.4.3節「種によるぶれの測り方」)。redo の判断には用いない。
    """
    widths = {hp: spread.width(list(measured[hp].values())) for hp in rounds}
    seeds = sorted({seed for hp in rounds for seed in measured[hp]}, key=lambda s: (s != original_seed, s))

    score_diff = []
    selection = []
    for case, replaced in cases.items():
        if replaced is None:
            continue
        before, keys = replaced
        for hp in (hp for hp in rounds if SCORE_DIFF in purposes[hp]):
            if not any(_key(SELECTION, hp, o.origin) in keys for o in SELECTION_ORIGINS):
                continue  # この場合には置き換えた回がない候補
            after_score, before_score = original_scores[hp], _score(before, hp, targets)
            difference = before_score - after_score
            score_diff.append(
                {
                    "case": case,
                    **asdict(hp),
                    "before": before_score,
                    "after": after_score,
                    "difference": difference,
                    "width": widths[hp],
                    "ok": spread.within_width(difference, widths[hp]),
                }
            )
        # 1段階目で選ぶ候補が変われば、2段階目の候補も変わり、推定していない回が要るため比べない
        chosen_changed = False
        for label, candidates in stages.items():
            original_best = spread.best({hp: original_scores[hp] for hp in candidates})
            row = {"case": case, "stage": label, "original": asdict(original_best), "before": None, "ok": False}
            if not chosen_changed:
                before_best = spread.best({hp: _score(before, hp, targets) for hp in candidates})
                row.update(before=asdict(before_best), ok=before_best == original_best)
                chosen_changed = not row["ok"]
            selection.append(row)

    seed_reruns = []
    for seed, by_case in seed_cases.items():
        for case, replaced in by_case.items():
            if replaced is None:
                continue
            before, keys = replaced
            for hp in rounds:
                if not any(_key(SELECTION, hp, o.origin) in keys for o in SELECTION_ORIGINS):
                    continue  # この種・この場合には置き換えた回がない候補
                after_score, before_score = measured[hp][seed], _score(before, hp, targets)
                seed_reruns.append(
                    {
                        "seed": seed,
                        "case": case,
                        **asdict(hp),
                        "before": before_score,
                        "after": after_score,
                        "difference": before_score - after_score,
                        "width": widths[hp],
                    }
                )

    draws = []
    noted = []
    for label, candidates in stages.items():
        ranked = [hp for hp in candidates if f"{RANK}:{label}" in purposes.get(hp, [])]
        others = [hp for hp in candidates if SCORE_DIFF in purposes.get(hp, []) and hp not in ranked]
        original_best = spread.best({hp: original_scores[hp] for hp in candidates})
        for seed in seeds:
            seed_best = spread.best({hp: measured[hp][seed] for hp in ranked})
            draws.append(
                {"stage": label, "seed": seed, "best": asdict(seed_best), "ok": seed_best == original_best}
            )
            leader = spread.best({hp: measured[hp][seed] for hp in ranked + others})
            if leader in others:
                noted.append({"stage": label, "seed": seed, "candidate": asdict(leader)})

    return {
        "seeds": seeds,
        "add_factor": spread.ADD_FACTOR,
        "thresholds": dict(limits),
        "candidates": [
            {
                **asdict(hp),
                "purposes": list(purposes[hp]),
                "round": rounds[hp],
                "scores": {str(seed): measured[hp][seed] for seed in seeds},
                "width": widths[hp],
            }
            for hp in rounds
        ],
        "cases": [{"case": case, "checked": replaced is not None} for case, replaced in cases.items()],
        "score_diff": score_diff,
        "selection": selection,
        "draws": draws,
        "score_diff_only_best": noted,
        "seed_reruns": seed_reruns,
        "redo": not (
            all(row["ok"] for row in score_diff)
            and all(row["ok"] for row in selection)
            and all(row["ok"] for row in draws)
        ),
    }


def evaluate_once(
    model: pd.DataFrame,
    specs: Sequence[VariableSpec],
    bvar: Forecaster,
    random_walk: Forecaster,
    fingerprint: str,
    kind: str,
    hp: Hyperparams,
    origin: Origin,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, xr.DataArray | None, xr.Dataset | None]:
    """推定1回：起点までのデータで推定し、起点より後の実績を入れて予測し、指標を求める。

    別プロセスで実行できるよう、モジュールの関数とし、引数と戻り値は pickle できるものだけにする。

    Returns:
        (点数の行, 収束の指標の行(目標と秒数の列はまだない), 分位点の行, 経路, 推定の結果)。経路と推定の結果
        (FittedModel.to_dataset)はテスト期間の回だけ返し、選定期間の回は保存しないため None とする
        (別プロセスから受け渡す量を減らす)。
    """
    endogenous = [s.name for s in specs if s.role is Role.ENDOGENOUS]
    given = [s.name for s in specs if s.role is not Role.ENDOGENOUS]
    train = model.loc[: origin.origin]
    periods = quarters(origin.origin + 1, origin.origin + origin.horizons[-1])
    future = model.loc[periods, given]
    actual = model.loc[periods, endogenous].to_numpy()

    bvar_fit = bvar.fit(train, specs, hp)
    bvar_paths = bvar_fit.simulate({"actual": future})["actual"]
    rw_fit = random_walk.fit(train, specs, hp)
    rw_paths = rw_fit.simulate({"actual": future})["actual"]

    base = {"period_kind": kind, **asdict(hp), "origin": str(origin.origin)}
    scores = pd.concat(
        [
            _score_rows(base, bvar_paths, actual, endogenous, BVAR),
            _score_rows(base, rw_paths, actual, endogenous, RANDOM_WALK),
        ],
        ignore_index=True,
    ).assign(fingerprint=fingerprint)
    diagnostics = _diagnostic_row(base, bvar_fit.diagnostics(), fingerprint)
    quantiles = _quantile_rows(base, bvar_paths, endogenous)
    if kind != TEST:
        return scores, diagnostics, quantiles, None, None
    return scores, diagnostics, quantiles, bvar_paths, bvar_fit.to_dataset()


def test_summary(
    scores: pd.DataFrame, chosen: Hyperparams, variables: Sequence[str]
) -> pd.DataFrame:
    """テスト期間の精度を、変数と期先の区切りごとにまとめる(4章の5.)。

    相対CRPS・相対RMSE は、区切りの中のすべての(起点, 期先)で平均してから割る(metrics.relative)。
    """
    rows = []
    run = _select(scores, TEST, chosen)
    for name in variables:
        for group in TEST_HORIZON_GROUPS:
            part = run[(run["variable"] == name) & run["horizon"].isin(list(group))]
            bvar = part[part["method"] == BVAR].sort_values(["origin", "horizon"])
            rw = part[part["method"] == RANDOM_WALK].sort_values(["origin", "horizon"])
            if bvar.empty:
                continue
            rows.append(
                {
                    "variable": name,
                    "horizons": f"{group[0]}-{group[-1]}",
                    "n": len(bvar),
                    "relative_crps": metrics.relative(bvar["crps"].to_numpy(), rw["crps"].to_numpy()),
                    "relative_rmse": metrics.rmse(bvar["error"].to_numpy())
                    / metrics.rmse(rw["error"].to_numpy()),
                    "coverage_90": float(bvar["covered"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _relative_crps(scores: pd.DataFrame, kind: str, hp: Hyperparams, name: str) -> float:
    """1つの候補・1つの変数の相対CRPS(すべての起点・期先で平均してから割る。4章の4.の2.)。"""
    run = _select(scores, kind, hp)
    part = run[run["variable"] == name]
    bvar = part[part["method"] == BVAR].sort_values(["origin", "horizon"])
    rw = part[part["method"] == RANDOM_WALK].sort_values(["origin", "horizon"])
    return metrics.relative(bvar["crps"].to_numpy(), rw["crps"].to_numpy())


def _select(scores: pd.DataFrame, kind: str, hp: Hyperparams) -> pd.DataFrame:
    mask = scores["period_kind"] == kind
    for column, value in asdict(hp).items():
        mask &= np.isclose(scores[column], value) if column in ("lam", "theta") else scores[column] == value
    return scores[mask]


def _score_rows(
    base: dict, paths: xr.DataArray, actual: np.ndarray, endogenous: Sequence[str], method: str
) -> pd.DataFrame:
    """1つの手法の、期先 × 変数ごとの CRPS・中央値の誤差・90%区間に入ったか。"""
    values = paths.transpose("period", "variable", "draw").sel(variable=list(endogenous)).to_numpy()
    crps = metrics.crps(values, actual)
    error = metrics.median_error(values, actual)
    covered = metrics.covered_90(values, actual)
    horizons, variables = np.meshgrid(
        np.arange(1, values.shape[0] + 1), np.asarray(endogenous), indexing="ij"
    )
    return pd.DataFrame(
        {
            **{k: [v] * crps.size for k, v in base.items()},
            "horizon": horizons.ravel(),
            "variable": variables.ravel(),
            "method": method,
            "crps": crps.ravel(),
            "error": error.ravel(),
            "covered": covered.ravel().astype(bool),
        }
    )


def _quantile_rows(base: dict, paths: xr.DataArray, endogenous: Sequence[str]) -> pd.DataFrame:
    values = paths.transpose("period", "variable", "draw").sel(variable=list(endogenous)).to_numpy()
    q = np.quantile(values, QUANTILES, axis=-1)  # 分位点 × 期 × 変数
    horizons, variables = np.meshgrid(
        np.arange(1, values.shape[0] + 1), np.asarray(endogenous), indexing="ij"
    )
    table = {k: [v] * horizons.size for k, v in base.items()}
    table["horizon"] = horizons.ravel()
    table["variable"] = variables.ravel()
    for column, level in zip(QUANTILE_COLUMNS[-len(QUANTILES) :], q):
        table[column] = level.ravel()
    return pd.DataFrame(table)


def _diagnostic_row(base: dict, diagnostics: Diagnostics | None, fingerprint: str) -> pd.DataFrame:
    if diagnostics is None:
        raise ValueError("Bayesian VAR が収束の指標を返さない")
    return pd.DataFrame([{**base, **asdict(diagnostics), "fingerprint": fingerprint}])


def _as_diagnostics(row) -> Diagnostics:
    return Diagnostics(
        max_rhat=float(row.max_rhat),
        min_ess_bulk=float(row.min_ess_bulk),
        min_ess_tail=float(row.min_ess_tail),
        divergences=int(row.divergences),
        max_depth_share=float(row.max_depth_share),
    )


def _key(kind: str, hp: Hyperparams, origin: pd.Period) -> tuple:
    return (kind, hp.p, hp.q_g, round(hp.lam, 10), round(hp.theta, 10), str(origin))


def _keys(table: pd.DataFrame) -> list[tuple]:
    if table.empty:
        return []
    return [
        (kind, int(p), int(q_g), round(float(lam), 10), round(float(theta), 10), str(origin))
        for kind, p, q_g, lam, theta, origin in table[list(RUN_KEY)].itertuples(index=False)
    ]


def _attempt_keys(table: pd.DataFrame) -> list[tuple]:
    """推定し直す前の回を、(回の鍵, 設定)で見分ける。"""
    if table.empty:
        return []
    settings = [
        Setting(round(float(level), 10), int(tune), int(draws))
        for level, tune, draws in table[list(SETTING_COLUMNS)].itertuples(index=False)
    ]
    return list(zip(_keys(table), settings))


def setting_lengths(bvars: Mapping[Setting, Forecaster]) -> dict[float, tuple[Setting, Setting]]:
    """目標ごとの(基準の長さ, 長いほう)。目標は上げる順に並べ、どの目標にも2つの長さを置く。"""
    levels = list(dict.fromkeys(setting.target_accept for setting in bvars))
    if not levels or levels != sorted(levels):
        raise ValueError(f"bvars は目標を上げる順に1つ以上並べる：{levels}")
    lengths = {}
    for level in levels:
        pair = sorted((s for s in bvars if s.target_accept == level), key=lambda s: (s.draws, s.tune))
        if len(pair) != 2 or not (pair[0].draws < pair[1].draws and pair[0].tune <= pair[1].tune):
            raise ValueError(f"目標 {level} には、基準の長さと、組を増やした長さの2つを置く：{pair}")
        lengths[level] = (pair[0], pair[1])
    return lengths


def _describe(hp: Hyperparams) -> str:
    return f"p={hp.p}, q_g={hp.q_g}, λ={hp.lam}, θ={hp.theta}"
