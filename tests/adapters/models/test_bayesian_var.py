"""adapters/models/bayesian_var.py のテスト。

MCMC を回さない部分(尺度、行列、事前分布)は手で計算した値や statsmodels と比べる。
MCMC を回すテストは slow にする。
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import xarray as xr

from adapters.file_io.processed import read_model
from adapters.models import bayesian_var
from adapters.models.bayesian_var import (
    TARGET_ACCEPTS,
    BayesianVAR,
    BayesianVARFit,
    Block,
    Column,
    Roles,
    ar_scale,
    design,
    max_lag,
    prior,
)
from adapters.variables import registered
from core.dummies import DUMMIES
from core.hyperparams import P_CANDIDATES, Q_G_CANDIDATES, Hyperparams
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from run_config.load import load


def _spec(name: str, role: Role, form: Form = Form.LEVEL) -> VariableSpec:
    return VariableSpec(name, name, role, form, Seasonal.NONE, "なし")


SPECS = (
    _spec("y1", Role.ENDOGENOUS),
    _spec("y2", Role.ENDOGENOUS),
    _spec("g", Role.TREATMENT),
    _spec("z", Role.EXOGENOUS),
    _spec("d_seen", Role.EXOGENOUS, Form.BINARY),  # 期間の中で1になる
    _spec("d_late", Role.EXOGENOUS, Form.BINARY),  # 期間の最後の期だけ1になる
    _spec("d_never", Role.EXOGENOUS, Form.BINARY),  # 期間の中で1にならない
    _spec("d_next", Role.EXOGENOUS, Form.BINARY),  # d_seen の次の期に1になる(ラグ0が d_seen のラグ1と同じ)
)


def _data(n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.period_range("2000Q1", periods=n, freq="Q-DEC")
    data = pd.DataFrame(rng.normal(size=(n, 4)).cumsum(axis=0), index=index, columns=["y1", "y2", "g", "z"])
    data["d_seen"] = 0
    data.iloc[10, data.columns.get_loc("d_seen")] = 1
    data["d_late"] = 0
    data.iloc[-1, data.columns.get_loc("d_late")] = 1
    data["d_never"] = 0
    data["d_next"] = 0
    data.iloc[11, data.columns.get_loc("d_next")] = 1
    return data


HP = Hyperparams(p=2, q_g=1, lam=0.2, theta=0.25)


def test_roles_follow_spec_order():
    roles = Roles.from_specs(SPECS)
    assert roles.endogenous == ("y1", "y2")
    assert roles.treatment == ("g",)
    assert roles.exogenous == ("z",)
    assert roles.dummies == ("d_seen", "d_late", "d_never", "d_next")


def test_design_columns_and_lags():
    data = _data()
    d = design(data, Roles.from_specs(SPECS), HP)
    start = max_lag(HP)
    assert start == 2  # max(p=2, q_g=1, q_z=1, q_d=2)
    assert d.index[0] == data.index[start]
    assert d.y.shape == (len(data) - start, 2)

    labels = [c.label for c in d.columns]
    assert labels[:8] == ["const", "y1@1", "y2@1", "y1@2", "y2@2", "g@0", "g@1", "z@0"]
    # ラグのずれ：y1@2 の t 行目は、元のデータの t+start-2 行目
    col = labels.index("y1@2")
    np.testing.assert_array_equal(d.x[:, col], data["y1"].to_numpy()[start - 2 : len(data) - 2])
    np.testing.assert_array_equal(d.y[:, 1], data["y2"].to_numpy()[start:])


def test_design_drops_all_zero_and_merges_identical_dummy_columns():
    d = design(_data(), Roles.from_specs(SPECS), HP)
    kept = [(c.variable, c.lag) for c in d.columns if c.block is Block.DUMMY]
    dropped = {(c.variable, c.lag) for c in d.dropped}
    merged = {((a.variable, a.lag), (b.variable, b.lag)) for a, b in d.merged}
    # ラグの小さい順に並ぶ。d_seen のラグ1・2は、先に出てくる d_next のラグ0・1と同じなので外れる
    assert kept == [("d_seen", 0), ("d_late", 0), ("d_next", 0), ("d_next", 1), ("d_next", 2)]
    # 最後の期に1になる出来事は、そのラグ1・2が期間に入らない
    assert dropped == {("d_late", 1), ("d_late", 2), ("d_never", 0), ("d_never", 1), ("d_never", 2)}
    # 値が同じ列は、先に残した列(ラグの小さい方)にまとめる
    assert merged == {(("d_seen", 1), ("d_next", 0)), (("d_seen", 2), ("d_next", 1))}
    assert np.linalg.matrix_rank(d.x) == d.x.shape[1]


def test_prior_matches_hand_calculation():
    d = design(_data(), Roles.from_specs(SPECS), HP)
    sigma = {"y1": 2.0, "y2": 0.5, "g": 4.0, "z": 1.0}
    mean, sd = prior(d, sigma, HP)
    row = {c.label: r for r, c in enumerate(d.columns)}
    lam, theta = HP.lam, HP.theta

    # 定数項・ダミー変数：100σ_j
    assert sd[row["const"], 0] == pytest.approx(200.0)
    assert sd[row["d_next@1"], 1] == pytest.approx(50.0)
    # A_1：自分は平均1・幅 λ、他の変数は平均0・幅 θλ·σ_j/σ_l
    assert mean[row["y1@1"], 0] == 1.0 and sd[row["y1@1"], 0] == pytest.approx(lam)
    assert mean[row["y2@1"], 0] == 0.0 and sd[row["y2@1"], 0] == pytest.approx(theta * lam * 2.0 / 0.5)
    # A_2：自分も平均0、幅 λ/2
    assert mean[row["y1@2"], 0] == 0.0 and sd[row["y1@2"], 0] == pytest.approx(lam / 2)
    assert sd[row["y1@2"], 1] == pytest.approx(theta * lam / 2 * 0.5 / 2.0)
    # B_i・C_i：平均0、幅 λ/(i+1)·σ_j/σ_l(θ は掛けない)
    assert sd[row["g@0"], 0] == pytest.approx(lam * 2.0 / 4.0)
    assert sd[row["g@1"], 1] == pytest.approx(lam / 2 * 0.5 / 4.0)
    assert sd[row["z@1"], 0] == pytest.approx(lam / 2 * 2.0 / 1.0)
    # 平均が0でないのは、自分の1期前の2つだけ
    assert np.count_nonzero(mean) == 2


def test_ar_scale_matches_statsmodels():
    data = _data(n=60)
    p = 2
    start = max(p, 2)
    rows = slice(start, None)
    x = pd.DataFrame({f"lag{i}": data["y1"].shift(i) for i in range(1, p + 1)})
    # d_late のラグ1・2と d_never はすべて0、d_seen のラグ1・2は d_next のラグ0・1と同じなので外れる
    x["ds0"] = data["d_seen"]
    x["dl0"] = data["d_late"]
    for lag in range(3):
        x[f"dn{lag}"] = data["d_next"].shift(lag)
    ols = sm.OLS(data["y1"].iloc[rows], sm.add_constant(x.iloc[rows])).fit()
    expected = np.sqrt(ols.scale)
    assert ar_scale(data, "y1", p, ("d_seen", "d_late", "d_never", "d_next")) == pytest.approx(expected)


def test_full_sample_dummy_columns():
    """本番(全期間)では、どの候補でもすべて0の列はなく、まとめるのは仕様書6.3節の表の7組だけ。

    なぜ確かめるか(外す列の守り(a)):
    - VAR の式は1〜L期前の値を右辺に使う(L は最も長いラグ。今の候補では最大4)。データは
      1994Q1 からで、推定に入る最初の式は L+1 期目の式なので、最初の L 期はラグの値を作るためだけに使う。
    - ダミー変数の列は、1とした四半期とその後2期(ラグ0〜2)に1が立つ。推定に入る式の期に
      1が1つもない列は、すべて0になって外れる。阪神・淡路大震災(1995Q1＝5期目)のラグ0の列は
      L≧5、ラグ1は L≧6、ラグ2は L≧7 で外れ、3列とも外れて出来事の情報がなくなるのは L≧7 のとき。
    - 一部の列が外れても困らない。外れる列が1になる期の式は推定に入っておらず、打ち消すずれがないため。
    - それでもテストを置くのは、(1) 仕様書6.3節の「全期間(本番)では、どの列も除かれない」という
      記述と実装を一致させるため(ラグの候補を変えたときに、記述が黙って事実と食い違うのを防ぐ)、
      (2) L≧7 にしたときに出来事が丸ごと抜け落ちるのを防ぐため。
    """
    config = load()
    data = read_model(config.paths.processed)
    specs = [plugin.spec for plugin in registered()] + [dummy.spec for dummy in DUMMIES]
    roles = Roles.from_specs(specs)
    assert len(roles.dummies) == 10
    for p in P_CANDIDATES:
        for q_g in Q_G_CANDIDATES:
            d = design(data, roles, Hyperparams(p, q_g, 0.2, 0.25))
            assert d.dropped == (), (p, q_g)
            merged = {((a.variable, a.lag), (b.variable, b.lag)) for a, b in d.merged}
            assert merged == EXPECTED_MERGED, (p, q_g)
            assert np.linalg.matrix_rank(d.x) == d.x.shape[1], (p, q_g)


EXPECTED_MERGED = {
    # (まとめる列, 残す列)。Research-Spec.md 6.3節「推定に用いるダミー変数の列」の表
    (("tax_rush_1997", 1), ("tax_hike_1997", 0)),
    (("tax_rush_1997", 2), ("tax_hike_1997", 1)),
    (("tax_rush_2014", 1), ("tax_hike_2014", 0)),
    (("tax_rush_2014", 2), ("tax_hike_2014", 1)),
    (("tax_rush_2019", 1), ("tax_hike_2019", 0)),
    (("tax_rush_2019", 2), ("tax_hike_2019", 1)),
    (("tax_hike_2019", 2), ("event_covid", 0)),
}


class _Sampled(Exception):
    """pm.sample に渡された引数を持ち帰るための例外。"""


def test_target_accept_is_passed_to_sampler(monkeypatch):
    """歩幅を合わせるときの目標が pm.sample(nutpie)に渡る。MCMC は回さない。"""

    def fake_sample(**kwargs):
        raise _Sampled(kwargs)

    monkeypatch.setattr(bayesian_var.pm, "sample", fake_sample)
    rng = np.random.default_rng(0)
    index = pd.period_range("1970Q1", periods=40, freq="Q-DEC")
    data = pd.DataFrame(rng.normal(size=(40, 2)), index=index, columns=["y1", "g"])
    specs = (_spec("y1", Role.ENDOGENOUS), _spec("g", Role.TREATMENT))
    for level in TARGET_ACCEPTS:
        with pytest.raises(_Sampled) as caught:
            BayesianVAR(1, 1, 1, 0, target_accept=level).fit(data, specs, Hyperparams(1, 0, 0.2, 0.25))
        kwargs = caught.value.args[0]
        assert kwargs["target_accept"] == level
        assert kwargs["nuts_sampler"] == "nutpie"
    assert BayesianVAR(1, 1, 1, 0).target_accept == TARGET_ACCEPTS[0] == 0.8  # nutpie の既定


def test_target_accept_must_be_one_of_the_levels():
    with pytest.raises(ValueError, match="target_accept"):
        BayesianVAR(1, 1, 1, 0, target_accept=0.85)


@pytest.mark.slow
def test_fit_recovers_coefficients():
    """人工データ(内生変数2つの VAR(1)＋処置変数)で、事後分布の平均が真の係数の近くに戻る。"""
    rng = np.random.default_rng(1)
    n = 200
    a = np.array([[0.5, 0.1], [0.0, 0.3]])  # a[j, l]：l の1期前が j に与える影響
    b = np.array([0.8, -0.4])
    g = rng.normal(size=n)
    y = np.zeros((n, 2))
    for t in range(1, n):
        y[t] = a @ y[t - 1] + b * g[t] + rng.normal(scale=0.5, size=2)
    index = pd.period_range("1970Q1", periods=n, freq="Q-DEC")
    data = pd.DataFrame({"y1": y[:, 0], "y2": y[:, 1], "g": g}, index=index)
    specs = (_spec("y1", Role.ENDOGENOUS), _spec("y2", Role.ENDOGENOUS), _spec("g", Role.TREATMENT))

    fitted = BayesianVAR(chains=2, draws=500, tune=500, seed=0).fit(data, specs, Hyperparams(1, 0, 1.0, 0.75))
    coef = fitted.idata.posterior["coef"].mean(dim=("chain", "draw"))
    assert coef.sel(column="y1@1", equation="y1") == pytest.approx(0.5, abs=0.1)
    assert coef.sel(column="y2@1", equation="y1") == pytest.approx(0.1, abs=0.1)
    assert coef.sel(column="g@0", equation="y1") == pytest.approx(0.8, abs=0.1)
    assert coef.sel(column="g@0", equation="y2") == pytest.approx(-0.4, abs=0.1)
    assert fitted.design.dropped == () and fitted.design.merged == ()
    assert Column(Block.CONSTANT, "", 0) in fitted.design.columns

    # 推定した結果で予測する。1期先の予測の平均は、真の式で計算した値に近い
    future = pd.DataFrame({"g": [1.0, 0.0]}, index=pd.period_range(index[-1] + 1, periods=2, freq="Q-DEC"))
    paths = fitted.simulate({"A": future})["A"]
    assert paths.sizes == {"draw": 1000, "period": 2, "variable": 2}
    expected = a @ y[-1] + b * 1.0
    np.testing.assert_allclose(paths.isel(period=0).mean("draw"), expected, atol=0.15)


# ---------------------------------------------------------------------------
# simulate(MCMC の結果の代わりに、決まった係数と誤差の共分散を入れて確かめる)
# ---------------------------------------------------------------------------

FUTURE_SEED = 123


def _fake_fit(data: pd.DataFrame, n_chains: int = 2, n_draws: int = 3, seed: int = 0) -> BayesianVARFit:
    """design は本物、パラメータの組は乱数で作った BayesianVARFit。"""
    roles = Roles.from_specs(SPECS)
    means = {name: float(data[name].mean()) for name in roles.scaled}
    centered = data.copy()
    for name, mean in means.items():
        centered[name] = data[name] - mean
    d = design(centered, roles, HP)
    rng = np.random.default_rng(seed)
    k, n_columns = len(d.endogenous), len(d.columns)
    coef = rng.normal(scale=0.2, size=(n_chains, n_draws, n_columns, k))
    stds = rng.uniform(0.5, 1.5, size=(n_chains, n_draws, k))
    rho = rng.uniform(-0.5, 0.5, size=(n_chains, n_draws))
    corr = np.ones((n_chains, n_draws, k, k))
    corr[..., 0, 1] = corr[..., 1, 0] = rho
    posterior = xr.Dataset(
        {
            "coef": (("chain", "draw", "column", "equation"), coef),
            "chol_stds": (("chain", "draw", "dim"), stds),
            "chol_corr": (("chain", "draw", "dim", "dim2"), corr),
        }
    )
    return BayesianVARFit(
        idata=SimpleNamespace(posterior=posterior),
        design=d,
        means=means,
        sigma={},
        history=data.iloc[-d.max_lag :],
        future_seed=FUTURE_SEED,
    )


def _future(data: pd.DataFrame, horizon: int, g: float = 0.0) -> pd.DataFrame:
    """予測の期間の処置変数・外生変数。ダミー変数はすべて0(d_late は期間の最後に1になったので外す列に入る)。"""
    index = pd.period_range(data.index[-1] + 1, periods=horizon, freq=data.index.freq)
    future = pd.DataFrame(0.0, index=index, columns=["g", "z", "d_seen", "d_late", "d_never", "d_next"])
    step = np.arange(horizon)
    future["g"] = 1.0 + 0.25 * step + g  # 期の数によらず、同じ期は同じ値
    future["z"] = -1.0 + 0.5 * step
    return future


def _data_for_simulate() -> pd.DataFrame:
    """d_late が期間の最後ではなく途中で1になるデータ(そのまま予測できるように)。"""
    data = _data()
    data["d_late"] = 0
    data.iloc[20, data.columns.get_loc("d_late")] = 1
    return data


def _by_hand(fit: BayesianVARFit, future: pd.DataFrame, override=None, errors: bool = True) -> np.ndarray:
    """1組ずつ、1期ずつ、design の列の定義どおりに計算した経路(組 × 期 × 内生変数)。

    override=(期, 内生変数の番号, 値) を渡すと、その期の値を計算した後に書き換える(step_hook と同じ)。
    errors=False なら将来の誤差を0にする(decompose と比べるとき)。
    """
    posterior = fit.idata.posterior
    coef = posterior["coef"].to_numpy().reshape(-1, len(fit.design.columns), 2)
    stds = posterior["chol_stds"].to_numpy().reshape(-1, 2)
    corr = posterior["chol_corr"].to_numpy().reshape(-1, 2, 2)
    endogenous = list(fit.design.endogenous)
    endo_means = np.array([fit.means[j] for j in endogenous])
    horizon = len(future)
    result = np.empty((len(coef), horizon, 2))
    for s in range(len(coef)):
        chol = np.linalg.cholesky(np.outer(stds[s], stds[s]) * corr[s])
        z = np.random.default_rng([FUTURE_SEED, s]).standard_normal((horizon, 2))
        series = pd.concat([fit.history, future]).astype(float)
        for step in range(horizon):
            t = fit.design.max_lag + step
            x = []
            for column in fit.design.columns:
                if column.block is Block.CONSTANT:
                    x.append(1.0)
                elif column.block is Block.DUMMY:
                    x.append(series[column.variable].iloc[t - column.lag])
                else:
                    x.append(series[column.variable].iloc[t - column.lag] - fit.means[column.variable])
            y = np.array(x) @ coef[s] + (chol @ z[step] if errors else 0.0) + endo_means
            if override is not None and override[0] == step:
                y[override[1]] = override[2]
            series.iloc[t, [series.columns.get_loc(j) for j in endogenous]] = y
            result[s, step] = y
    return result


def test_simulate_matches_hand_calculation():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 5)
    paths = fit.simulate({"A": future})["A"]
    assert paths.dims == ("draw", "period", "variable")
    assert list(paths["variable"].values) == ["y1", "y2"]
    assert list(paths["period"].values) == [str(q) for q in future.index]
    assert paths.sizes["draw"] == 6  # 2チェーン × 3組
    np.testing.assert_allclose(paths.to_numpy(), _by_hand(fit, future))


def test_decompose_path_is_zero_error_path_averaged_over_draws():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 5)
    result = fit.decompose({"A": future})["A"]
    expected = _by_hand(fit, future, errors=False).mean(axis=0)
    np.testing.assert_allclose(result["path"].to_numpy(), expected)
    np.testing.assert_allclose(result["start"].to_numpy(), data[["y1", "y2"]].iloc[-1].to_numpy())
    assert list(result["period"].values) == [str(q) for q in future.index]


def test_decompose_contributions_add_up_to_changes():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 5)
    result = fit.decompose({"A": future})["A"]
    levels = np.vstack([result["start"].to_numpy(), result["path"].to_numpy()])
    np.testing.assert_allclose(result["contribution"].sum("factor").to_numpy(), np.diff(levels, axis=0))
    assert list(result["factor"].values) == [
        "constant",
        "own_lags",
        "lags:y1",
        "lags:y2",
        "treatment:g",
        "exogenous:z",
        "dummies",
    ]


def test_decompose_splits_terms_by_hand():
    """1期目は、すべての項が推定期間の最後の値と未来の外生変数だけで決まるので、手で分けて確かめる。"""
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 3)
    result = fit.decompose({"A": future})["A"].isel(period=0)
    coef = fit.idata.posterior["coef"].to_numpy().reshape(-1, len(fit.design.columns), 2)
    columns = fit.design.columns
    centered = {n: data[n] - fit.means[n] for n in ("y1", "y2")}
    row = {(c.block, c.variable, c.lag): r for r, c in enumerate(columns)}

    def lag_term(source: str, eq: int) -> float:
        return sum(
            centered[source].iloc[-lag] * coef[:, row[(Block.ENDOGENOUS, source, lag)], eq]
            for lag in range(1, HP.p + 1)
        ).mean()

    contribution = result["contribution"]
    for eq, name in enumerate(["y1", "y2"]):
        other = "y2" if name == "y1" else "y1"
        cell = contribution.sel(variable=name)
        np.testing.assert_allclose(cell.sel(factor="constant"), coef[:, row[(Block.CONSTANT, "", 0)], eq].mean())
        np.testing.assert_allclose(cell.sel(factor="own_lags"), lag_term(name, eq) - centered[name].iloc[-1])
        np.testing.assert_allclose(cell.sel(factor=f"lags:{other}"), lag_term(other, eq))
        assert float(cell.sel(factor=f"lags:{name}")) == 0.0


def test_decompose_without_hook_has_no_step_hook_factor_and_same_draws_across_scenarios():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 4)
    other = future.assign(g=future["g"] + 1.0)
    result = fit.decompose({"A": future, "B": other})
    assert "step_hook" not in result["A"]["factor"].values
    np.testing.assert_allclose(result["A"]["path"].to_numpy(), fit.decompose({"A": future})["A"]["path"].to_numpy())
    np.testing.assert_allclose(
        result["B"]["path"].to_numpy(), _by_hand(fit, other, errors=False).mean(axis=0)
    )


def test_decompose_hook_change_goes_to_step_hook_factor_and_next_lag():
    """hook が書き換えた値は次の期のラグになり、書き換えた分は要因 step_hook に入る(simulate と同じ扱い)。"""
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 5)
    seen = []

    def hook(step, paths):
        seen.append(step)
        if step == 1:
            paths["A"][:, step, 0] = 3.0

    result = fit.decompose({"A": future}, step_hook=hook)["A"]
    assert seen == list(range(5))
    expected = _by_hand(fit, future, override=(1, 0, 3.0), errors=False)
    np.testing.assert_allclose(result["path"].to_numpy(), expected.mean(axis=0))
    levels = np.vstack([result["start"].to_numpy(), result["path"].to_numpy()])
    np.testing.assert_allclose(result["contribution"].sum("factor").to_numpy(), np.diff(levels, axis=0))
    hook_part = result["contribution"].sel(factor="step_hook")
    before = _by_hand(fit, future, errors=False)[:, 1, 0]
    np.testing.assert_allclose(float(hook_part.isel(period=1, variable=0)), (3.0 - before).mean())
    assert float(abs(hook_part.drop_sel(period=hook_part["period"].values[1])).max()) == 0.0
    assert float(hook_part.isel(period=1, variable=1)) == 0.0


def test_coefficient_summary_adds_lags_and_skips_dummies():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    table = fit.coefficient_summary()
    coef = fit.idata.posterior["coef"].to_numpy().reshape(-1, len(fit.design.columns), 2)
    row = {(c.block, c.variable, c.lag): r for r, c in enumerate(fit.design.columns)}
    own = coef[:, row[(Block.ENDOGENOUS, "y1", 1)], 0] + coef[:, row[(Block.ENDOGENOUS, "y1", 2)], 0]
    got = table.set_index(["equation", "factor"])
    np.testing.assert_allclose(got.loc[("y1", "own_lags"), "mean"], own.mean())
    np.testing.assert_allclose(got.loc[("y1", "own_lags"), "q95"], np.quantile(own, 0.95))
    treatment = coef[:, row[(Block.TREATMENT, "g", 0)], 1] + coef[:, row[(Block.TREATMENT, "g", 1)], 1]
    np.testing.assert_allclose(got.loc[("y2", "treatment:g"), "mean"], treatment.mean())
    assert ("y1", "lags:y1") not in got.index
    assert not any(f.startswith("dummies") for f in table["factor"])


def test_history_terms_rebuild_design_with_posterior_mean():
    """項の合計は「行列 × 係数の事後平均 − 前の期の値」、change との差は推定の誤差の事後平均になる。"""
    data = _data_for_simulate()
    fit = _fake_fit(data)
    result = fit.history_terms(data)
    d = fit.design
    mean_coef = fit.idata.posterior["coef"].to_numpy().reshape(-1, len(d.columns), 2).mean(axis=0)
    previous = data[["y1", "y2"]].iloc[d.max_lag - 1 : -1].to_numpy() - [fit.means["y1"], fit.means["y2"]]
    np.testing.assert_allclose(result["term"].sum("factor").to_numpy(), d.x @ mean_coef - previous)
    np.testing.assert_allclose(result["change"].to_numpy(), d.y - previous)
    assert list(result["period"].values) == [str(q) for q in d.index]
    assert list(result["factor"].values) == [
        "constant",
        "own_lags",
        "lags:y1",
        "lags:y2",
        "treatment:g",
        "exogenous:z",
        "dummies",
    ]
    np.testing.assert_allclose(
        result["treatment_value"].sel(treatment="g").to_numpy(), (data["g"] - fit.means["g"]).iloc[d.max_lag :]
    )
    assert float(result["term"].sel(variable="y1", factor="lags:y1").__abs__().max()) == 0.0


def test_history_terms_rejects_other_data():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    changed = data.copy()
    changed.iloc[-1, changed.columns.get_loc("y1")] += 1.0
    with pytest.raises(ValueError):
        fit.history_terms(changed)


def test_with_history_replaces_last_values_without_changing_original():
    """過去の値の一部を差し替えた写しは、差し替えた値をラグに使って予測する。元の推定の結果は変えない。"""
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 3)
    last = fit.history.index[-1]
    before = fit.history.copy()
    changed = fit.with_history(pd.DataFrame({"g": [fit.history.loc[last, "g"] + 5.0]}, index=[last]))
    assert changed.history.loc[last, "g"] == pytest.approx(before.loc[last, "g"] + 5.0)
    pd.testing.assert_frame_equal(fit.history, before)
    assert changed.future_seed == fit.future_seed and changed.means == fit.means
    paths = changed.simulate({"A": future})["A"].to_numpy()
    np.testing.assert_allclose(paths, _by_hand(changed, future))
    assert not np.allclose(paths, fit.simulate({"A": future})["A"].to_numpy())
    with pytest.raises(ValueError, match="過去の値にない"):
        fit.with_history(pd.DataFrame({"g": [1.0]}, index=[last + 1]))
    with pytest.raises(ValueError, match="過去の値にない"):
        fit.with_history(pd.DataFrame({"nope": [1.0]}, index=[last]))


def test_simulate_errors_do_not_depend_on_scenarios_or_horizon():
    """組 s の誤差は種と s だけで決まる。シナリオの数・期の数・呼ぶ回数で変わらない(7.5節)。"""
    data = _data_for_simulate()
    fit = _fake_fit(data)
    short = fit.simulate({"A": _future(data, 2)})["A"]
    both = fit.simulate({"A": _future(data, 4), "B": _future(data, 4, g=1.0)})
    np.testing.assert_array_equal(both["A"].to_numpy()[:, :2, :], short.to_numpy())
    np.testing.assert_array_equal(fit.simulate({"A": _future(data, 2)})["A"].to_numpy(), short.to_numpy())
    # シナリオどうしの差は処置変数の違いだけから生まれる(誤差は打ち消し合う)
    assert not np.allclose(both["A"].to_numpy(), both["B"].to_numpy())


def test_simulate_step_hook_changes_next_lags():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 3)

    def hook(step, paths):
        if step == 0:
            paths["A"][:, 0, 0] = 100.0  # 1期目の y1 を書き換える

    hooked = fit.simulate({"A": future}, step_hook=hook)["A"].to_numpy()
    assert np.all(hooked[:, 0, 0] == 100.0)

    # 書き換えた値が2期目以降のラグになることを、手の計算でも同じ書き換えをして確かめる
    np.testing.assert_allclose(hooked, _by_hand(fit, future, override=(0, 0, 100.0)))


def test_simulate_rejects_values_in_dropped_dummy_columns():
    """推定の期間で最後の期だけ1になった d_late は、ラグ1・2を外している。予測の1期目にラグ1が1になる。"""
    data = _data()
    fit = _fake_fit(data)
    assert Column(Block.DUMMY, "d_late", 1) in fit.design.dropped
    with pytest.raises(ValueError, match="d_late@1"):
        fit.simulate({"A": _future(data, 2)})


def test_simulate_rejects_new_event_in_dropped_dummy():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 3)
    future.iloc[1, future.columns.get_loc("d_never")] = 1
    with pytest.raises(ValueError, match="d_never@0.*2期目"):
        fit.simulate({"A": _future(data, 3), "B": future})


def test_simulate_rejects_mismatch_in_merged_dummy_columns():
    """d_seen のラグ1は d_next のラグ0にまとめた。d_seen だけが1になると食い違う。"""
    data = _data_for_simulate()
    fit = _fake_fit(data)
    future = _future(data, 3)
    future.iloc[0, future.columns.get_loc("d_seen")] = 1
    # d_seen@0 は残した列なので1期目は通るが、2期目に d_seen@1 と d_next@0 が食い違う
    with pytest.raises(ValueError, match="d_seen@1.*2期目"):
        fit.simulate({"A": future})
    future.iloc[1, future.columns.get_loc("d_next")] = 1  # 実データと同じく、次の期に d_next も1
    future.iloc[2, future.columns.get_loc("d_next")] = 0
    fit.simulate({"A": future})


def test_simulate_checks_future_index_and_columns():
    data = _data_for_simulate()
    fit = _fake_fit(data)
    with pytest.raises(ValueError, match="次の期"):
        fit.simulate({"A": _future(data, 3).iloc[1:]})
    with pytest.raises(ValueError, match="期間が違う"):
        fit.simulate({"A": _future(data, 3), "B": _future(data, 2)})
    with pytest.raises(ValueError, match="列がない"):
        fit.simulate({"A": _future(data, 3).drop(columns="z")})
    future = _future(data, 3)
    future.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="欠けた値"):
        fit.simulate({"A": future})


def test_diagnostics_skip_constant_correlation_diagonal():
    """収束の指標は z・τ・相関の対角より上だけで測る。対角(つねに1)は計算できないため外す。"""
    fit = _fake_fit(_data_for_simulate(), n_chains=4, n_draws=200, seed=3)
    rng = np.random.default_rng(4)
    posterior = fit.idata.posterior.assign(
        z=(("chain", "draw", "column", "equation"), rng.standard_normal(fit.idata.posterior["coef"].shape))
    )
    diverging = np.zeros((4, 200), dtype=bool)
    diverging[1, 5] = diverging[2, 7] = True
    stats = xr.Dataset(
        {
            "diverging": (("chain", "draw"), diverging),
            "maxdepth_reached": (("chain", "draw"), np.arange(800).reshape(4, 200) % 4 == 0),
        }
    )
    fit.idata = SimpleNamespace(posterior=posterior, sample_stats=stats)
    result = fit.diagnostics()
    assert np.isfinite([result.max_rhat, result.min_ess_bulk, result.min_ess_tail]).all()
    assert result.max_rhat < 1.05
    assert result.divergences == 2
    assert result.max_depth_share == pytest.approx(0.25)
    assert not result.converged  # 発散が2回あるため


def test_diagnostics_detect_chains_that_disagree():
    """チェーンごとに別の所にとどまっていれば、R-hat が目安を超える。"""
    fit = _fake_fit(_data_for_simulate(), n_chains=4, n_draws=200, seed=3)
    rng = np.random.default_rng(5)
    z = rng.standard_normal(fit.idata.posterior["coef"].shape)
    z[0] += 3.0  # 1本目のチェーンだけずれている
    posterior = fit.idata.posterior.assign(z=(("chain", "draw", "column", "equation"), z))
    stats = xr.Dataset(
        {
            "diverging": (("chain", "draw"), np.zeros((4, 200), dtype=bool)),
            "maxdepth_reached": (("chain", "draw"), np.zeros((4, 200), dtype=bool)),
        }
    )
    fit.idata = SimpleNamespace(posterior=posterior, sample_stats=stats)
    assert fit.diagnostics().max_rhat > 1.01


# ---------------------------------------------------------------------------
# 保存と読み直し(to_dataset・restore)
# ---------------------------------------------------------------------------


def test_round_trip_through_netcdf_gives_same_paths_and_diagnostics(tmp_path):
    """fit.nc に書いて読み直しても、予測の経路と収束の指標が変わらない。将来の誤差の種は保存した値を使う。"""
    data = _data_for_simulate()
    fit = _fake_fit(data, n_chains=2, n_draws=50, seed=7)
    rng = np.random.default_rng(8)
    posterior = fit.idata.posterior.assign(
        z=(("chain", "draw", "column", "equation"), rng.standard_normal(fit.idata.posterior["coef"].shape))
    ).assign_attrs(created_at="2026-11-25")  # NetCDF に書けない attrs が混ざっても外す
    stats = xr.Dataset(
        {
            "diverging": (("chain", "draw"), np.zeros((2, 50), dtype=bool)),
            "maxdepth_reached": (("chain", "draw"), np.arange(100).reshape(2, 50) % 5 == 0),
        }
    )
    fit.idata = SimpleNamespace(posterior=posterior, sample_stats=stats)
    fit.sigma = {name: 1.0 + i for i, name in enumerate(fit.means)}
    path = tmp_path / "fit.nc"
    fit.to_dataset().to_netcdf(path, engine="h5netcdf")
    restored = BayesianVAR(1, 1, 1, seed=999).restore(xr.load_dataset(path, engine="h5netcdf"))

    assert restored.future_seed == FUTURE_SEED
    assert restored.design.columns == fit.design.columns
    assert restored.design.dropped == fit.design.dropped and restored.design.merged == fit.design.merged
    assert restored.design.endogenous == fit.design.endogenous and restored.design.max_lag == fit.design.max_lag
    assert restored.means == pytest.approx(fit.means) and restored.sigma == pytest.approx(fit.sigma)
    pd.testing.assert_frame_equal(restored.history, fit.history.astype(float), check_freq=False)
    future = _future(data, 4)
    np.testing.assert_allclose(
        restored.simulate({"A": future})["A"].to_numpy(), fit.simulate({"A": future})["A"].to_numpy()
    )
    assert restored.diagnostics() == fit.diagnostics()
