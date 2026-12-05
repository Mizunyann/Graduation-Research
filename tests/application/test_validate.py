"""validate 段階(application/validate.py)のテスト。

偽物の予測の手法(tests/fakes.py の FakeForecaster)と、結果をメモリに持つ書き出しを使い、
手順の決まり(起点より後のデータを推定に混ぜない、重なる候補を推定し直さない、再開、
目安を満たさない回を設定を変えて推定し直す、それでも満たさなければ比べる前に止めるなど)を確かめる。
"""

from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from application import validate
from adapters.models.bayesian_var import TARGET_ACCEPTS
from application.ports import Diagnostics
from core.hyperparams import Hyperparams, stage1_candidates
from core.timeline import FULL_SAMPLE, SELECTION_ORIGINS, TEST_ORIGINS
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from fakes import CONVERGED, FakeForecaster

SPECS = [
    VariableSpec("gdp", "GDP", Role.ENDOGENOUS, Form.LOG100, Seasonal.NONE, "兆円", is_target=True),
    VariableSpec("rate", "金利", Role.ENDOGENOUS, Form.LEVEL, Seasonal.NONE, "%", is_target=True),
    VariableSpec("cpi", "物価", Role.ENDOGENOUS, Form.LOG100, Seasonal.NONE, "指数"),
    VariableSpec("oil", "原油", Role.EXOGENOUS, Form.LOG100, Seasonal.NONE, "ドル"),
    VariableSpec("spend", "支出", Role.TREATMENT, Form.LOG100, Seasonal.NONE, "兆円"),
]

N_SELECTION = len(SELECTION_ORIGINS)


@pytest.fixture
def model():
    rng = np.random.default_rng(1)
    values = np.cumsum(rng.standard_normal((len(FULL_SAMPLE), len(SPECS))), axis=0)
    return pd.DataFrame(values, index=FULL_SAMPLE, columns=[s.name for s in SPECS])


class MemoryOutputs:
    """結果をメモリに持つ書き出し。表に行を書き足す途中で止めることもできる。

    Args:
        stop_after: diagnostics.csv の行がこの数になった後、次の回の点数と分位点を書いてから、
            収束の指標を書く前に止める。
        stop_rejected: 推定し直す前の回の点数を書いてから、収束の指標を書く前に1回だけ止める。
    """

    def __init__(self, stop_after: int | None = None, stop_rejected: bool = False):
        self.tables = {
            name: pd.DataFrame(columns=list(columns)) for name, columns in validate.TABLE_COLUMNS.items()
        }
        self.paths = {}
        self.fits = {}
        self.written = {}
        self.stop_after = stop_after
        self.stop_rejected = stop_rejected
        self.rewrites = []

    @property
    def scores(self):
        return self.tables[validate.SCORES]

    @property
    def diagnostics(self):
        return self.tables[validate.DIAGNOSTICS]

    @property
    def quantiles(self):
        return self.tables[validate.QUANTILE_FILE]

    def outputs(self):
        return validate.Outputs(
            read_table=lambda name: self.tables[name].copy(),
            append_table=self._append,
            rewrite_table=self._rewrite,
            write_paths=lambda origin, paths: self.paths.__setitem__(str(origin), paths),
            read_paths=lambda origin: self.paths[str(origin)],
            write_fit=lambda origin, ds: self.fits.__setitem__(str(origin), ds),
            read_fit=lambda origin: self.fits.get(str(origin)),
            write_drivers=lambda name, t: self.written.__setitem__(name, t),
            write_selection=lambda t: self.written.__setitem__("selection", t),
            write_selected=lambda hp: self.written.__setitem__("selected", hp),
            write_test_summary=lambda t: self.written.__setitem__("test_summary", t),
        )

    def _rewrite(self, name, table):
        self.rewrites.append(name)
        self.tables[name] = table.copy()

    def _append(self, name, rows):
        assert list(rows.columns) == list(validate.TABLE_COLUMNS[name])
        if name == validate.DIAGNOSTICS and self.stop_after is not None:
            if len(self.diagnostics) >= self.stop_after:
                raise KeyboardInterrupt  # 点数を書いた後、収束の指標を書く前に止まった場合
        if name == validate.REJECTED_DIAGNOSTICS and self.stop_rejected:
            self.stop_rejected = False
            raise KeyboardInterrupt
        self.tables[name] = pd.concat([self.tables[name], rows], ignore_index=True)


DIVERGENT = Diagnostics(
    max_rhat=1.001, min_ess_bulk=1000.0, min_ess_tail=1000.0, divergences=2, max_depth_share=0.0
)


SLOW = Diagnostics(max_rhat=1.05, min_ess_bulk=1000.0, min_ess_tail=1000.0, divergences=0, max_depth_share=0.0)
"""発散はないが、R-hat が目安を満たさない指標。"""

BASE = {level: validate.Setting(level, 10, 30) for level in TARGET_ACCEPTS}
LONGER = {level: validate.Setting(level, 20, 60) for level in TARGET_ACCEPTS}
"""目標ごとの、基準の長さと、組を増やした長さ。"""


def by_setting(diagnostics):
    """設定ごとの偽物の Bayesian VAR。diagnostics(設定, hp) が収束の指標を返す。"""
    return {
        setting: FakeForecaster(diagnostics=lambda hp, setting=setting: diagnostics(setting, hp))
        for level in TARGET_ACCEPTS
        for setting in (BASE[level], LONGER[level])
    }


def levels(*fakes):
    """目標を上げる順の、基準の長さの Bayesian VAR。省略した目標と長いほうは、目安をすべて満たす偽物にする。"""
    fakes = list(fakes) + [FakeForecaster() for _ in range(len(TARGET_ACCEPTS) - len(fakes))]
    bvars = {}
    for level, fake in zip(TARGET_ACCEPTS, fakes):
        bvars[BASE[level]] = fake
        bvars[LONGER[level]] = FakeForecaster()
    return bvars


def divergent_at(failing, *bad_levels):
    """failing の候補だけ、bad_levels の目標で(長さによらず)発散がある Bayesian VAR の並び。"""
    return by_setting(
        lambda setting, hp: DIVERGENT if setting.target_accept in bad_levels and hp == failing else CONVERGED
    )


def run(model, store, bvar=None, fingerprint="abc", bvars=None):
    bvars = bvars or levels(bvar or FakeForecaster())
    rw = FakeForecaster(diagnostics=None)
    chosen = validate.run(model, SPECS, bvars, rw, fingerprint, store.outputs())
    return chosen, bvars[BASE[TARGET_ACCEPTS[0]]], rw


def is_run_of(table, hp):
    return (table["p"] == hp.p) & (table["q_g"] == hp.q_g) & np.isclose(table["lam"], hp.lam) & np.isclose(
        table["theta"], hp.theta
    )


def best_at(target: Hyperparams):
    """target だけ経路の幅を実績の動きに合わせ、ほかは広すぎる幅にする(target の点数が最もよくなる)。"""

    def spread(hp):
        same_lags = (hp.p, hp.q_g) == (target.p, target.q_g)
        same_prior = np.isclose(hp.lam, target.lam) and np.isclose(hp.theta, target.theta)
        if same_lags and same_prior:
            return 1.0
        return 4.0 if same_lags else 8.0

    return spread


def test_uses_only_data_up_to_origin_and_actual_future(model):
    store = MemoryOutputs()
    _, bvar, _ = run(model, store)
    for (data, _), fit in zip(bvar.calls, bvar.fits):
        origin = data.index[-1]
        assert data.index[0] == FULL_SAMPLE[0]
        future = fit.futures[0]
        assert future.index[0] == origin + 1  # 起点より後は推定に混ざらず、予測にだけ使う
        assert list(future.columns) == ["oil", "spend"]  # 外生変数と処置変数の実績
        pd.testing.assert_frame_equal(future, model.loc[future.index, ["oil", "spend"]])


def test_runs_each_candidate_and_origin_once(model):
    store = MemoryOutputs()
    chosen, bvar, rw = run(model, store)
    # 1段階目9通り＋2段階目のうち重ならない11通り、それぞれ7つの起点。テスト期間は5つの起点
    assert len(bvar.calls) == (9 + 11) * N_SELECTION + len(TEST_ORIGINS)
    assert len(rw.calls) == len(bvar.calls)
    keys = [(hp, data.index[-1]) for data, hp in bvar.calls]
    assert len(set(keys)) == len(keys)
    # 2段階目のうち1段階目と重なる候補(λ=0.2, θ=0.25)は、選定期間では7回だけ推定する
    overlap = Hyperparams(chosen.p, chosen.q_g, 0.2, 0.25)
    selection_origins = {o.origin for o in SELECTION_ORIGINS}
    assert sum(hp == overlap and q in selection_origins for hp, q in keys) == N_SELECTION


def test_selects_lowest_score_in_two_stages(model):
    target = Hyperparams(2, 2, 0.1, 0.5)
    store = MemoryOutputs()
    chosen, _, _ = run(model, store, bvar=FakeForecaster(spread=best_at(target)))
    assert chosen == target
    assert store.written["selected"] == target
    selection = store.written["selection"]
    assert list(selection["stage"].value_counts().sort_index()) == [9, 12]
    assert selection["chosen"].sum() == 2
    picked = selection[selection["chosen"]]
    assert list(zip(picked["p"], picked["q_g"])) == [(2, 2), (2, 2)]


def test_test_period_summary_and_paths(model):
    store = MemoryOutputs()
    run(model, store)
    assert sorted(store.paths) == [str(o.origin) for o in TEST_ORIGINS]
    summary = store.written["test_summary"]
    assert set(summary["variable"]) == {"gdp", "rate", "cpi"}  # 目的変数に限らず、内生変数すべて
    assert list(summary[summary["variable"] == "gdp"]["horizons"]) == ["1-4", "5-8", "9-18"]
    # 起点が後になるほど、テスト期間の終わり(2026Q2)までの期先は少ない
    gdp = summary[summary["variable"] == "gdp"].set_index("horizons")
    assert gdp.loc["1-4", "n"] == sum(min(4, o.horizons[-1]) for o in TEST_ORIGINS)
    assert gdp.loc["9-18", "n"] == sum(max(0, o.horizons[-1] - 8) for o in TEST_ORIGINS)
    assert summary[["relative_crps", "relative_rmse", "coverage_90"]].notna().all().all()


def test_keeps_test_fits_and_writes_driver_tables(model):
    store = MemoryOutputs()
    _, bvar, _ = run(model, store)
    origins = [str(o.origin) for o in TEST_ORIGINS]
    assert sorted(store.fits) == origins
    # 要因分けは、保存した推定の結果を読み直したものに、検証と同じ実績の未来を渡して行う
    assert len(bvar.restored) == len(TEST_ORIGINS)
    for origin, fit in zip(TEST_ORIGINS, bvar.restored):
        future = fit.futures[0]
        assert future.index[0] == origin.origin + 1
        assert len(future) == origin.horizons[-1]
        pd.testing.assert_frame_equal(future, model.loc[future.index, ["oil", "spend"]])
    drivers = store.written[validate.DRIVERS]
    assert list(drivers.columns) == ["origin", "period", "variable", "factor", "contribution"]
    assert sorted(drivers["origin"].unique()) == origins
    paths = store.written[validate.DRIVER_PATHS]
    assert list(paths.columns) == ["origin", "period", "variable", "start", "path", "actual"]
    row = paths[(paths["origin"] == "2022Q4") & (paths["variable"] == "rate")].iloc[0]
    assert row["period"] == "2023Q1"
    assert row["actual"] == model.loc[pd.Period("2023Q1", "Q"), "rate"]
    assert row["start"] == model.loc[pd.Period("2022Q4", "Q"), "rate"]
    coefficients = store.written[validate.DRIVER_COEFFICIENTS]
    assert list(coefficients.columns) == ["origin", "equation", "factor", "mean", "q05", "q95"]
    assert len(coefficients) == len(TEST_ORIGINS) * 3


def test_test_fits_reestimates_only_missing_fits_with_recorded_setting(model):
    store = MemoryOutputs()
    chosen, _, _ = run(model, store)
    missing = [TEST_ORIGINS[0].origin, TEST_ORIGINS[2].origin]
    for origin in missing:
        del store.fits[str(origin)]
    del store.written[validate.DRIVERS]
    bvars = levels(FakeForecaster())
    validate.run_test_fits(model, SPECS, bvars, FakeForecaster(diagnostics=None), "abc", chosen, store.outputs())
    first = bvars[BASE[TARGET_ACCEPTS[0]]]
    assert [data.index[-1] for data, _ in first.calls] == missing
    assert all(hp == chosen for _, hp in first.calls)
    assert sorted(store.fits) == [str(o.origin) for o in TEST_ORIGINS]
    assert validate.DRIVERS in store.written


def test_test_fits_stops_when_paths_differ(model):
    store = MemoryOutputs()
    chosen, _, _ = run(model, store)
    origin = str(TEST_ORIGINS[1].origin)
    del store.fits[origin]
    store.paths[origin] = store.paths[origin] + 1.0
    with pytest.raises(RuntimeError, match="食い違う"):
        validate.run_test_fits(
            model, SPECS, levels(FakeForecaster()), FakeForecaster(diagnostics=None), "abc", chosen, store.outputs()
        )
    assert origin not in store.fits


def test_test_fits_requires_finished_test_runs(model):
    store = MemoryOutputs()
    with pytest.raises(RuntimeError, match="まだ済んでいない"):
        validate.run_test_fits(
            model,
            SPECS,
            levels(FakeForecaster()),
            FakeForecaster(diagnostics=None),
            "abc",
            Hyperparams(1, 0, 0.05, 0.25),
            store.outputs(),
        )


def test_quantiles_are_kept_for_every_run(model):
    store = MemoryOutputs()
    run(model, store)
    assert len(store.quantiles) == len(store.scores) // 2  # BVAR の行だけ(ランダムウォークは残さない)
    levels = validate.QUANTILE_COLUMNS[-len(validate.QUANTILES) :]
    q = store.quantiles[list(levels)].to_numpy(dtype=float)
    assert (np.diff(q, axis=1) >= 0).all()


def test_resumes_after_interruption_without_repeating(model):
    store = MemoryOutputs(stop_after=10)
    with pytest.raises(KeyboardInterrupt):
        run(model, store)
    assert len(store.diagnostics) == 10
    assert len(store.scores) > 10 * len(SPECS)  # 11回目の点数は書かれたが、収束の指標は書かれていない
    store.stop_after = None
    _, bvar, _ = run(model, store)
    # 11回目の点数と分位点の行を除いて書き直した
    assert store.rewrites == [validate.SCORES, validate.QUANTILE_FILE]
    assert len(bvar.calls) == (9 + 11) * N_SELECTION + len(TEST_ORIGINS) - 10
    assert len(store.diagnostics) == (9 + 11) * N_SELECTION + len(TEST_ORIGINS)
    rows = store.scores[[*validate.RUN_KEY, "horizon", "variable", "method"]]
    assert not rows.duplicated().any()  # どの回の行も1回分だけある
    assert not store.quantiles[[*validate.RUN_KEY, "horizon", "variable"]].duplicated().any()


def test_stops_when_fingerprint_differs(model):
    store = MemoryOutputs(stop_after=3)
    with pytest.raises(KeyboardInterrupt):
        run(model, store)
    store.stop_after = None
    with pytest.raises(ValueError, match="--restart"):
        run(model, store, fingerprint="other")


def test_stops_before_comparing_when_not_converged(model):
    failing = stage1_candidates()[4]
    bvars = by_setting(lambda setting, hp: SLOW if hp == failing else CONVERGED)
    store = MemoryOutputs()
    with pytest.raises(validate.NotConvergedError, match=f"{N_SELECTION}回"):
        run(model, store, bvars=bvars)
    assert "selection" not in store.written
    assert len(bvars[BASE[TARGET_ACCEPTS[0]]].calls) == 9 * N_SELECTION  # 1段階目をすべて回してから止まる
    assert len(bvars[LONGER[TARGET_ACCEPTS[0]]].calls) == N_SELECTION  # 組を増やしても満たさない
    for level in TARGET_ACCEPTS[1:]:  # 発散でなければ目標は上げない
        assert bvars[BASE[level]].calls == bvars[LONGER[level]].calls == []
    assert len(store.tables[validate.REJECTED_DIAGNOSTICS]) == N_SELECTION


def test_retries_with_longer_chains_when_rhat_fails(model):
    failing = stage1_candidates()[4]
    first = TARGET_ACCEPTS[0]
    bvars = by_setting(lambda setting, hp: SLOW if hp == failing and setting == BASE[first] else CONVERGED)
    store = MemoryOutputs()
    run(model, store, bvars=bvars)
    assert "selection" in store.written  # 組を増やして推定し直した回で比べる
    assert [hp for _, hp in bvars[LONGER[first]].calls] == [failing] * N_SELECTION
    for level in TARGET_ACCEPTS[1:]:
        assert bvars[BASE[level]].calls == []
    diagnostics = store.diagnostics
    is_failing = is_run_of(diagnostics, failing)
    assert set(zip(diagnostics.loc[is_failing, "tune"], diagnostics.loc[is_failing, "draws"])) == {(20, 60)}
    assert set(diagnostics.loc[is_failing, "target_accept"]) == {first}
    assert set(zip(diagnostics.loc[~is_failing, "tune"], diagnostics.loc[~is_failing, "draws"])) == {(10, 30)}
    rejected = store.tables[validate.REJECTED_DIAGNOSTICS]
    assert len(rejected) == N_SELECTION
    assert (rejected["divergences"] == 0).all()
    assert set(zip(rejected["target_accept"], rejected["tune"], rejected["draws"])) == {(first, 10, 30)}
    for name in (validate.REJECTED_SCORES, validate.REJECTED_QUANTILES):
        table = store.tables[name]
        assert set(zip(table["target_accept"], table["tune"], table["draws"])) == {(first, 10, 30)}
    rows = store.scores[[*validate.RUN_KEY, "horizon", "variable", "method"]]
    assert not rows.duplicated().any()


def test_lengthens_chains_at_target_without_divergences(model):
    failing = stage1_candidates()[4]
    first, second = TARGET_ACCEPTS[:2]

    def diagnostics(setting, hp):
        if hp != failing:
            return CONVERGED
        if setting.target_accept == first:
            return DIVERGENT
        return SLOW if setting == BASE[second] else CONVERGED

    bvars = by_setting(diagnostics)
    store = MemoryOutputs()
    run(model, store, bvars=bvars)
    assert bvars[LONGER[first]].calls == []  # 発散があれば、組を増やさずに目標を上げる
    assert len(bvars[LONGER[second]].calls) == N_SELECTION
    failing_rows = store.diagnostics[is_run_of(store.diagnostics, failing)]
    assert set(zip(failing_rows["target_accept"], failing_rows["draws"])) == {(second, 60)}
    rejected = store.tables[validate.REJECTED_DIAGNOSTICS]
    assert sorted(set(zip(rejected["target_accept"], rejected["draws"]))) == [(first, 30), (second, 30)]


def test_stops_when_longer_chains_diverge(model):
    failing = stage1_candidates()[4]
    first = TARGET_ACCEPTS[0]

    def diagnostics(setting, hp):
        if hp != failing:
            return CONVERGED
        return SLOW if setting == BASE[first] else DIVERGENT

    bvars = by_setting(diagnostics)
    store = MemoryOutputs()
    with pytest.raises(validate.NotConvergedError, match=f"{N_SELECTION}回"):
        run(model, store, bvars=bvars)
    for level in TARGET_ACCEPTS[1:]:  # 長いほうで発散が出ても、目標は上げずに止める
        assert bvars[BASE[level]].calls == bvars[LONGER[level]].calls == []


def test_resumes_longer_chains_after_interruption(model):
    failing = stage1_candidates()[0]
    first = TARGET_ACCEPTS[0]
    store = MemoryOutputs(stop_after=0)
    with pytest.raises(KeyboardInterrupt):  # 最初の回を基準の長さで記録し、長いほうの指標を書く前に止まった
        run(model, store, bvars=by_setting(lambda s, hp: SLOW if hp == failing and s == BASE[first] else CONVERGED))
    assert len(store.tables[validate.REJECTED_DIAGNOSTICS]) == 1
    store.stop_after = None
    bvars = by_setting(lambda s, hp: SLOW if hp == failing and s == BASE[first] else CONVERGED)
    run(model, store, bvars=bvars)
    first_origin = SELECTION_ORIGINS[0].origin
    again = [data.index[-1] for data, hp in bvars[BASE[first]].calls if hp == failing]
    assert first_origin not in again  # 記録した基準の長さの回は推定し直さない
    longer = [data.index[-1] for data, hp in bvars[LONGER[first]].calls if hp == failing]
    assert first_origin in longer  # 止まった長いほうの回は回し直す
    assert bvars[BASE[TARGET_ACCEPTS[1]]].calls == []  # 目標は上げない
    assert len(store.tables[validate.REJECTED_DIAGNOSTICS]) == N_SELECTION
    rows = store.scores[[*validate.RUN_KEY, "horizon", "variable", "method"]]
    assert not rows.duplicated().any()


def test_each_target_needs_two_lengths(model):
    store = MemoryOutputs()
    bvars = {setting: fake for setting, fake in levels().items() if setting != LONGER[TARGET_ACCEPTS[1]]}
    with pytest.raises(ValueError, match="2つ"):
        run(model, store, bvars=bvars)


def test_retries_with_higher_target_accept_when_divergent(model):
    failing = stage1_candidates()[4]
    bvars = divergent_at(failing, TARGET_ACCEPTS[0])
    store = MemoryOutputs()
    run(model, store, bvars=bvars)
    assert "selection" in store.written  # 推定し直した回で比べる
    second = bvars[BASE[TARGET_ACCEPTS[1]]]
    assert [hp for _, hp in second.calls] == [failing] * N_SELECTION
    assert bvars[BASE[TARGET_ACCEPTS[2]]].calls == []
    assert all(bvars[LONGER[level]].calls == [] for level in TARGET_ACCEPTS)
    is_failing = (store.diagnostics["p"] == failing.p) & (store.diagnostics["q_g"] == failing.q_g)
    assert set(store.diagnostics.loc[is_failing, "target_accept"]) == {TARGET_ACCEPTS[1]}
    assert set(store.diagnostics.loc[~is_failing, "target_accept"]) == {TARGET_ACCEPTS[0]}
    rejected = store.tables[validate.REJECTED_DIAGNOSTICS]
    assert len(rejected) == N_SELECTION
    assert set(rejected["target_accept"]) == {TARGET_ACCEPTS[0]}
    assert (rejected["divergences"] == DIVERGENT.divergences).all()
    rejected_scores = store.tables[validate.REJECTED_SCORES]
    is_failing_score = (store.scores["p"] == failing.p) & (store.scores["q_g"] == failing.q_g)
    is_failing_score &= store.scores["period_kind"] == validate.SELECTION
    assert len(rejected_scores) == is_failing_score.sum()  # 推定し直した後と同じ行の数
    rejected_quantiles = store.tables[validate.REJECTED_QUANTILES]
    assert len(rejected_quantiles) == is_failing_score.sum() // 2  # BVAR の行だけ
    assert set(rejected_quantiles["target_accept"]) == {TARGET_ACCEPTS[0]}
    rows = store.scores[[*validate.RUN_KEY, "horizon", "variable", "method"]]
    assert not rows.duplicated().any()  # 推定し直す前の回は本体の表に入らない


def test_stops_when_divergences_remain_at_last_target(model):
    failing = stage1_candidates()[4]
    store = MemoryOutputs()
    with pytest.raises(validate.NotConvergedError, match=f"{N_SELECTION}回"):
        run(model, store, bvars=divergent_at(failing, *TARGET_ACCEPTS))
    rejected = store.tables[validate.REJECTED_DIAGNOSTICS]
    assert sorted(set(rejected["target_accept"])) == list(TARGET_ACCEPTS[:-1])
    assert len(rejected) == N_SELECTION * (len(TARGET_ACCEPTS) - 1)
    last = store.diagnostics[store.diagnostics["divergences"] > 0]
    assert set(last["target_accept"]) == {TARGET_ACCEPTS[-1]}  # 最後の目標の回は本体の表に書く


def test_resumes_retry_after_interruption(model):
    failing = stage1_candidates()[0]
    store = MemoryOutputs(stop_rejected=True)
    with pytest.raises(KeyboardInterrupt):
        run(model, store, bvars=divergent_at(failing, TARGET_ACCEPTS[0]))
    assert store.tables[validate.REJECTED_DIAGNOSTICS].empty
    assert not store.tables[validate.REJECTED_SCORES].empty  # 点数だけ書いて止まった
    run(model, store, bvars=divergent_at(failing, TARGET_ACCEPTS[0]))
    assert validate.REJECTED_SCORES in store.rewrites
    assert validate.REJECTED_QUANTILES in store.rewrites
    rejected = store.tables[validate.REJECTED_SCORES]
    key = [*validate.RUN_KEY, *validate.SETTING_COLUMNS, "horizon", "variable", "method"]
    assert not rejected[key].duplicated().any()
    quantiles = store.tables[validate.REJECTED_QUANTILES]
    assert not quantiles[[*validate.RUN_KEY, *validate.SETTING_COLUMNS, "horizon", "variable"]].duplicated().any()
    assert len(store.tables[validate.REJECTED_DIAGNOSTICS]) == N_SELECTION


def test_resume_skips_targets_already_rejected(model):
    failing = stage1_candidates()[0]
    store = MemoryOutputs(stop_after=1)
    with pytest.raises(KeyboardInterrupt):
        run(model, store, bvars=divergent_at(failing, TARGET_ACCEPTS[0]))
    # 最初の起点は 0.8 で発散して 0.9 で済んだ。2つ目の起点は 0.8 で発散して記録され、
    # 0.9 で推定した後、収束の指標を書く前に止まった
    assert len(store.diagnostics) == 1
    assert len(store.tables[validate.REJECTED_DIAGNOSTICS]) == 2
    bvars = divergent_at(failing, TARGET_ACCEPTS[0])
    store.stop_after = None
    run(model, store, bvars=bvars)
    again = {data.index[-1] for data, hp in bvars[BASE[TARGET_ACCEPTS[0]]].calls if hp == failing}
    # 0.8 で記録した2つの起点は、0.8 では推定し直さない
    assert again == {o.origin for o in SELECTION_ORIGINS[2:]}
    second = [data.index[-1] for data, hp in bvars[BASE[TARGET_ACCEPTS[1]]].calls if hp == failing]
    assert SELECTION_ORIGINS[1].origin in second  # 止まった 0.9 の回は回し直す
    assert len(store.tables[validate.REJECTED_DIAGNOSTICS]) == N_SELECTION


def test_target_accepts_must_increase(model):
    store = MemoryOutputs()
    bvars = dict(reversed(list(levels(FakeForecaster()).items())))
    with pytest.raises(ValueError, match="上げる順"):
        run(model, store, bvars=bvars)


@pytest.mark.parametrize(
    "diagnostics",
    [
        Diagnostics(1.0, 399.0, 1000.0, 0, 0.0),
        Diagnostics(1.0, 1000.0, 399.0, 0, 0.0),
        Diagnostics(1.0, 1000.0, 1000.0, 1, 0.0),
        Diagnostics(float("nan"), 1000.0, 1000.0, 0, 0.0),
    ],
)
def test_convergence_thresholds(diagnostics):
    assert not diagnostics.converged
    assert Diagnostics(1.0099, 400.0, 400.0, 0, 0.9).converged


# ---------------------------------------------------------------------------
# 種によるぶれ(run_seed_spread。7.4.3節)
# ---------------------------------------------------------------------------

SEEDS = (11, 12)


def graded(hp):
    """候補ごとに違う経路の幅(点数が候補ごとに違うようにする)。"""
    return 1.0 + 0.3 * hp.p + 0.2 * hp.q_g + 2.0 * hp.lam + hp.theta


def original_run(model, bvars=None):
    store = MemoryOutputs()
    bvars = bvars or levels(FakeForecaster(spread=graded))
    validate.run(model, SPECS, bvars, FakeForecaster(diagnostics=None), "abc", store.outputs())
    return store


def stage_scores(store):
    """もとの結果の、段階ごとの候補の点数。"""
    targets = [s.name for s in SPECS if s.is_target]
    stages = validate._stage_candidates(store.scores, store.diagnostics, targets)
    return {
        label: {hp: validate._score(store.scores, hp, targets) for hp in c} for label, c in stages.items()
    }


def seed_spread(model, original, spreads, bvars_for=None):
    """種ごとに spreads[seed] の幅の偽物で run_seed_spread を回す。(結果, 種ごとの記録, 書いたもの) を返す。"""
    stores = {seed: MemoryOutputs() for seed in SEEDS}
    fakes = {}
    runs = []
    for seed in SEEDS:
        bvars = bvars_for(seed) if bvars_for else levels(FakeForecaster(spread=spreads[seed]))
        fakes[seed] = bvars[BASE[TARGET_ACCEPTS[0]]]
        runs.append(
            validate.SeedRun(seed, bvars, FakeForecaster(diagnostics=None), f"s{seed}", stores[seed].outputs())
        )
    written = {}
    check = validate.run_seed_spread(
        model,
        SPECS,
        original.outputs(),
        1,
        "abc",
        runs,
        write_spread=lambda t: written.__setitem__("spread", t),
        write_check=lambda c: written.__setitem__("check", c),
    )
    return check, fakes, written


def test_seed_spread_measures_top_two_and_needs_no_redo_when_seeds_agree(model):
    original = original_run(model)
    before = {name: table.copy() for name, table in original.tables.items()}
    check, fakes, written = seed_spread(model, original, {seed: graded for seed in SEEDS})

    scores = stage_scores(original)
    expected = []
    for by_hp in scores.values():
        for hp in sorted(by_hp, key=by_hp.get)[:2]:
            if hp not in expected:
                expected.append(hp)
    measured = [Hyperparams(c["p"], c["q_g"], c["lam"], c["theta"]) for c in check["candidates"]]
    assert measured == expected  # 幅が0なら測り足さない
    for fake in fakes.values():
        assert len(fake.calls) == len(expected) * N_SELECTION  # 選定期間だけ、測る候補だけ推定する
        assert {hp for _, hp in fake.calls} == set(expected)
    assert all(c["width"] == 0 for c in check["candidates"])
    assert check["seeds"] == [1, *SEEDS]
    assert len(written["spread"]) == len(expected) * (1 + len(SEEDS))
    assert all(row["ok"] for row in check["draws"]) and all(row["ok"] for row in check["selection"])
    assert check["score_diff"] == [] and check["redo"] is False
    for name, table in original.tables.items():  # もとの結果は書き換えない
        pd.testing.assert_frame_equal(table, before[name])


def test_seed_spread_adds_candidates_and_flags_rank_change(model):
    original = original_run(model)
    scores = stage_scores(original)
    second_stage = scores[validate.STAGES[1]]
    first, second = sorted(second_stage, key=second_stage.get)[:2]

    def swapped(hp):  # 種12では、2段階目の1位と2位の幅を入れ替える
        return graded(second) if hp == first else graded(first) if hp == second else graded(hp)

    def blown(hp):  # 種11では、2段階目の1位の幅を大きく外し、幅を大きくする(測り足す候補が出る)
        return 20.0 if hp == first else graded(hp)

    check, fakes, _ = seed_spread(model, original, {11: blown, 12: swapped})

    rows = {(row["stage"], row["seed"]): row for row in check["draws"]}
    assert rows[(validate.STAGES[1], 12)]["best"] == asdict(second)
    assert not rows[(validate.STAGES[1], 12)]["ok"]
    assert all(rows[(validate.STAGES[0], seed)]["ok"] for seed in (1, *SEEDS))  # 1段階目は動かさない
    assert check["redo"] is True

    widths = {Hyperparams(c["p"], c["q_g"], c["lam"], c["theta"]): c for c in check["candidates"]}
    limit = 2 * max(widths[first]["width"], widths[second]["width"])
    assert check["thresholds"][validate.STAGES[1]] == pytest.approx(limit)
    ordered = sorted(second_stage, key=second_stage.get)
    added = [hp for hp in ordered[2:] if second_stage[hp] - second_stage[first] < limit]
    assert added
    for hp in added:  # 2回目に測り足し、どの種でも推定する
        assert f"{validate.RANK}:{validate.STAGES[1]}" in widths[hp]["purposes"]
        assert sum(called == hp for _, called in fakes[11].calls) == N_SELECTION


def test_seed_spread_compares_score_before_rerun(model):
    original_scores = stage_scores(original_run(model))[validate.STAGES[0]]
    failing = sorted(original_scores, key=original_scores.get)[-1]  # 順位が入れ替わりうる候補に入らない候補

    def bvars_for_original():
        bvars = {setting: FakeForecaster(spread=graded) for setting in (*BASE.values(), *LONGER.values())}
        # 最初の設定でだけ、failing は発散し、経路の幅も違う
        bvars[BASE[TARGET_ACCEPTS[0]]] = FakeForecaster(
            spread=lambda hp: 9.0 if hp == failing else graded(hp),
            diagnostics=lambda hp: DIVERGENT if hp == failing else CONVERGED,
        )
        return bvars

    original = original_run(model, bvars_for_original())
    assert set(original.tables[validate.REJECTED_SCORES]["p"]) == {failing.p}
    check, fakes, _ = seed_spread(model, original, {seed: graded for seed in SEEDS})

    row = check["score_diff"][0]
    assert (row["p"], row["q_g"], row["lam"], row["theta"]) == tuple(asdict(failing).values())
    targets = [s.name for s in SPECS if s.is_target]
    cases = validate._before_cases(
        original.scores,
        original.diagnostics,
        original.tables[validate.REJECTED_DIAGNOSTICS],
        original.tables[validate.REJECTED_SCORES],
    )
    before = validate._score(cases[validate.NO_RERUN][0], failing, targets)
    assert row["before"] == pytest.approx(before) and row["before"] != pytest.approx(row["after"])
    assert row["width"] == 0 and row["ok"] is False  # 種で動かないのに、推定し直す前と後で点数が違う
    assert row["case"] == validate.NO_RERUN
    assert check["cases"] == [
        {"case": validate.NO_RERUN, "checked": True},
        {"case": validate.DIVERGENCE_ONLY, "checked": False},  # 両方の扱いを行った回がない
    ]
    assert check["redo"] is True
    assert sum(hp == failing for _, hp in fakes[11].calls) == N_SELECTION  # 点数の差のために測る
    entry = next(
        c for c in check["candidates"] if Hyperparams(c["p"], c["q_g"], c["lam"], c["theta"]) == failing
    )
    assert entry["purposes"] == [validate.SCORE_DIFF]


def test_seed_spread_lists_reruns_of_a_seed_without_checking_them(model):
    """ぶれを測る種で推定し直した回は、差を seed_reruns に並べるだけで、やり直しの判断には用いない。"""
    original = original_run(model)
    first_stage = stage_scores(original)[validate.STAGES[0]]
    leader = min(first_stage, key=first_stage.get)

    def bvars_for(seed):
        bvars = {setting: FakeForecaster(spread=graded) for setting in (*BASE.values(), *LONGER.values())}
        if seed == 11:  # 種11の最初の設定でだけ、leader は発散し、経路の幅も違う
            bvars[BASE[TARGET_ACCEPTS[0]]] = FakeForecaster(
                spread=lambda hp: 9.0 if hp == leader else graded(hp),
                diagnostics=lambda hp: DIVERGENT if hp == leader else CONVERGED,
            )
        return bvars

    check, _, _ = seed_spread(model, original, {}, bvars_for=bvars_for)

    [row] = check["seed_reruns"]
    assert (row["seed"], row["case"]) == (11, validate.NO_RERUN)
    assert (row["p"], row["q_g"], row["lam"], row["theta"]) == tuple(asdict(leader).values())
    entry = next(
        c for c in check["candidates"] if Hyperparams(c["p"], c["q_g"], c["lam"], c["theta"]) == leader
    )
    assert row["after"] == pytest.approx(entry["scores"]["11"]) and row["width"] == entry["width"]
    assert row["before"] != pytest.approx(row["after"])
    assert row["difference"] == pytest.approx(row["before"] - row["after"])
    assert check["score_diff"] == [] and check["redo"] is False  # 差が幅(0)を超えても、やり直しにしない


def test_seed_spread_lists_both_cases_when_a_seed_used_both_handlings(model):
    """ぶれを測る種で両方の扱いを行った回があれば、推定し直す前の結果の2通りを seed_reruns に並べる。"""
    original = original_run(model)
    first_stage = stage_scores(original)[validate.STAGES[0]]
    leader = min(first_stage, key=first_stage.get)
    first, second = TARGET_ACCEPTS[:2]
    # 種11の leader は、0.8 で発散し、0.9 の基準の長さで R-hat が目安を満たさず、0.9 の長いほうで済む
    widths = {BASE[first]: 5.0, BASE[second]: 7.0}

    def bvars_for(seed):
        bvars = {}
        for setting in (*BASE.values(), *LONGER.values()):
            if seed != 11 or setting not in widths:
                bvars[setting] = FakeForecaster(spread=graded)
                continue
            bad = DIVERGENT if setting == BASE[first] else SLOW
            bvars[setting] = FakeForecaster(
                spread=lambda hp, w=widths[setting]: w if hp == leader else graded(hp),
                diagnostics=lambda hp, bad=bad: bad if hp == leader else CONVERGED,
            )
        return bvars

    check, _, _ = seed_spread(model, original, {}, bvars_for=bvars_for)

    targets = [s.name for s in SPECS if s.is_target]

    def score_with(width):
        """leader のすべての回を width の幅で推定したときの、leader の点数。"""
        store = original_run(model, levels(FakeForecaster(spread=lambda hp: width if hp == leader else graded(hp))))
        return validate._score(store.scores, leader, targets)

    rows = {row["case"]: row for row in check["seed_reruns"]}
    assert [(row["seed"], row["case"]) for row in check["seed_reruns"]] == [
        (11, validate.NO_RERUN),
        (11, validate.DIVERGENCE_ONLY),
    ]
    assert rows[validate.NO_RERUN]["before"] == pytest.approx(score_with(5.0))  # 0.8 の基準の長さの回
    assert rows[validate.DIVERGENCE_ONLY]["before"] == pytest.approx(score_with(7.0))  # 0.9 の基準の長さの回
    for row in rows.values():
        assert (row["p"], row["q_g"], row["lam"], row["theta"]) == tuple(asdict(leader).values())
        assert row["after"] == pytest.approx(score_with(graded(leader)))  # 0.9 の長いほうの回
        assert row["difference"] == pytest.approx(row["before"] - row["after"])
    assert check["redo"] is False  # 種の側の差は、やり直しの判断に用いない


def test_seed_spread_requires_finished_original_with_same_fingerprint(model):
    with pytest.raises(ValueError, match="済んでいない"):
        seed_spread(model, MemoryOutputs(), {seed: graded for seed in SEEDS})
    original = original_run(model)
    original.tables[validate.SCORES] = original.scores.assign(fingerprint="old")
    with pytest.raises(ValueError, match="目印"):
        seed_spread(model, original, {seed: graded for seed in SEEDS})


def test_seed_spread_stops_when_a_seed_does_not_converge(model):
    original = original_run(model)
    with pytest.raises(validate.NotConvergedError):
        seed_spread(model, original, {}, bvars_for=lambda seed: by_setting(lambda setting, hp: SLOW))


def test_before_cases_follow_the_steps_of_the_handling(model):
    """推定し直す前の結果の2通り。両方の扱いを行った回があるときだけ、発散の扱いだけ行った場合を作る。"""
    both = Hyperparams(1, 0, 0.2, 0.25)  # 0.8 で発散、0.9 で R-hat が目安を満たさず、0.9 の長いほうで済む
    longer_only = Hyperparams(1, 2, 0.2, 0.25)  # 0.8 で R-hat が目安を満たさず、0.8 の長いほうで済む
    widths = {
        BASE[TARGET_ACCEPTS[0]]: {both: 5.0, longer_only: 6.0},
        BASE[TARGET_ACCEPTS[1]]: {both: 7.0},
    }
    bvars = {}
    for setting in (*BASE.values(), *LONGER.values()):

        def diagnose(hp, setting=setting):
            if hp == both and setting == BASE[TARGET_ACCEPTS[0]]:
                return DIVERGENT
            if (hp == both and setting == BASE[TARGET_ACCEPTS[1]]) or (
                hp == longer_only and setting == BASE[TARGET_ACCEPTS[0]]
            ):
                return SLOW
            return CONVERGED

        table = widths.get(setting, {})
        bvars[setting] = FakeForecaster(
            spread=lambda hp, t=table: t.get(hp, graded(hp)), diagnostics=diagnose
        )
    original = original_run(model, bvars)
    cases = validate._before_cases(
        original.scores,
        original.diagnostics,
        original.tables[validate.REJECTED_DIAGNOSTICS],
        original.tables[validate.REJECTED_SCORES],
    )
    targets = [s.name for s in SPECS if s.is_target]

    def score_with(spread_of, hp):
        """すべての回を spread_of の幅で推定したときの、hp の点数。"""
        store = original_run(model, levels(FakeForecaster(spread=spread_of)))
        return validate._score(store.scores, hp, targets)

    no_rerun, no_rerun_keys = cases[validate.NO_RERUN]
    divergence_only, divergence_keys = cases[validate.DIVERGENCE_ONLY]
    # 推定し直さなかった場合：どちらの候補も最初の設定(0.8 の基準の長さ)の回
    first = widths[BASE[TARGET_ACCEPTS[0]]]
    for hp in (both, longer_only):
        expected = score_with(lambda h: first.get(h, graded(h)), hp)
        assert validate._score(no_rerun, hp, targets) == pytest.approx(expected)
    # 発散の扱いだけ行った場合：both は 0.9 の基準の長さ、longer_only は最初の設定と同じ回
    expected = score_with(lambda h: 7.0 if h == both else graded(h), both)
    assert validate._score(divergence_only, both, targets) == pytest.approx(expected)
    assert validate._score(divergence_only, longer_only, targets) == pytest.approx(
        validate._score(no_rerun, longer_only, targets)
    )
    assert no_rerun_keys == divergence_keys  # どちらも、長くした回と発散した回の両方を置き換える

    # 長くする扱いだけなら、発散の扱いだけ行った場合は作らない
    only = original_run(
        model,
        by_setting(lambda setting, hp: SLOW if hp == longer_only and setting in BASE.values() else CONVERGED),
    )
    cases = validate._before_cases(
        only.scores,
        only.diagnostics,
        only.tables[validate.REJECTED_DIAGNOSTICS],
        only.tables[validate.REJECTED_SCORES],
    )
    assert cases[validate.DIVERGENCE_ONLY] is None
