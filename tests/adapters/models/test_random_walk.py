"""adapters/models/random_walk.py のテスト。予測分布は core/metrics.py の決め方を正解とする。"""

import numpy as np
import pandas as pd
import pytest

from adapters.models.bayesian_var import BayesianVAR
from adapters.models.random_walk import RandomWalk
from core.hyperparams import Hyperparams
from core.metrics import step_sd
from core.variable_spec import Form, Role, Seasonal, VariableSpec


def _spec(name: str, role: Role) -> VariableSpec:
    return VariableSpec(name, name, role, Form.LEVEL, Seasonal.NONE, "なし")


SPECS = (
    _spec("y1", Role.ENDOGENOUS),
    _spec("g", Role.TREATMENT),
    _spec("y2", Role.ENDOGENOUS),
    _spec("z", Role.EXOGENOUS),
)
HP = Hyperparams(p=2, q_g=1, lam=0.2, theta=0.25)


def _data(n: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.period_range("2000Q1", periods=n, freq="Q-DEC")
    return pd.DataFrame(rng.normal(size=(n, 4)).cumsum(axis=0), index=index, columns=["y1", "g", "y2", "z"])


def _futures(data: pd.DataFrame, horizon: int, names=("A",)) -> dict[str, pd.DataFrame]:
    index = pd.period_range(data.index[-1] + 1, periods=horizon, freq="Q-DEC")
    # 値は使わないので、中身は何でもよい
    return {name: pd.DataFrame({"g": 0.0, "z": 0.0}, index=index) for name in names}


def test_simulate_shape_and_coords():
    data = _data()
    fit = RandomWalk(n_draws=50, seed=1).fit(data, SPECS, HP)
    paths = fit.simulate(_futures(data, 3, names=("A", "B")))
    assert set(paths) == {"A", "B"}
    a = paths["A"]
    assert a.dims == ("draw", "period", "variable")
    assert a.shape == (50, 3, 2)
    assert a["period"].values.tolist() == ["2007Q3", "2007Q4", "2008Q1"]
    assert a["variable"].values.tolist() == ["y1", "y2"]  # specs の内生変数の順
    # どのシナリオにも同じ経路を返す
    np.testing.assert_array_equal(a.values, paths["B"].values)


def test_paths_follow_normal_with_sqrt_h_sd():
    data = _data()
    fit = RandomWalk(n_draws=20_000, seed=1).fit(data, SPECS, HP)
    a = fit.simulate(_futures(data, 9))["A"]
    for j, name in enumerate(["y1", "y2"]):
        s = step_sd(data[name].to_numpy())
        last = data[name].iloc[-1]
        for h in (1, 4, 9):
            x = a.isel(period=h - 1).sel(variable=name).values
            assert x.mean() == pytest.approx(last, abs=4 * np.sqrt(h) * s / np.sqrt(len(x)))
            assert x.std(ddof=1) == pytest.approx(np.sqrt(h) * s, rel=0.03)


def test_paths_are_cumulative_steps_from_draw_seed():
    # 経路は default_rng([将来の誤差の種, draw]) の乱数を期の順に積み上げたもの
    data = _data()
    fit = RandomWalk(n_draws=3, seed=5).fit(data, SPECS, HP)
    a = fit.simulate(_futures(data, 4))["A"].values
    for draw in range(3):
        z = np.random.default_rng([fit.future_seed, draw]).standard_normal((4, 2))
        expected = fit.origin_values + z.cumsum(axis=0) * fit.step_sds
        np.testing.assert_allclose(a[draw], expected)


def test_paths_are_reproducible_and_do_not_depend_on_horizon_or_scenarios():
    data = _data()
    fit = RandomWalk(n_draws=20, seed=3).fit(data, SPECS, HP)
    short = fit.simulate(_futures(data, 2))["A"].values
    long = fit.simulate(_futures(data, 5, names=("A", "B", "C")))["A"].values
    again = RandomWalk(n_draws=20, seed=3).fit(data, SPECS, HP).simulate(_futures(data, 5))["A"].values
    np.testing.assert_array_equal(short, long[:, :2])
    np.testing.assert_array_equal(long, again)


def test_future_seed_differs_from_bayesian_var_seeds():
    for seed in (1, 2):
        bvar = BayesianVAR(chains=1, draws=1, tune=1, seed=seed)
        rw = RandomWalk(n_draws=1, seed=seed)
        assert rw.future_seed not in {bvar.mcmc_seed, bvar.future_seed}


def test_simulate_checks_future_index():
    data = _data()
    fit = RandomWalk(n_draws=5, seed=1).fit(data, SPECS, HP)
    with pytest.raises(ValueError):
        fit.simulate({})
    gap = {"A": pd.DataFrame(index=pd.period_range(data.index[-1] + 2, periods=2, freq="Q-DEC"))}
    with pytest.raises(ValueError):
        fit.simulate(gap)
    futures = _futures(data, 2, names=("A",)) | _futures(data, 3, names=("B",))
    with pytest.raises(ValueError):
        fit.simulate(futures)


def test_fit_rejects_bad_data():
    data = _data()
    data.iloc[3, data.columns.get_loc("y2")] = np.nan
    with pytest.raises(ValueError):
        RandomWalk(n_draws=5, seed=1).fit(data, SPECS, HP)
    with pytest.raises(ValueError):
        RandomWalk(n_draws=5, seed=1).fit(_data().drop(columns="y1"), SPECS, HP)
    with pytest.raises(ValueError):
        RandomWalk(n_draws=5, seed=1).fit(_data(), SPECS[1:2], HP)  # 内生変数がない
    with pytest.raises(ValueError):
        RandomWalk(n_draws=0, seed=1)


def test_saving_is_not_supported():
    data = _data()
    rw = RandomWalk(n_draws=5, seed=1)
    with pytest.raises(NotImplementedError):
        rw.fit(data, SPECS, HP).to_dataset()
    with pytest.raises(NotImplementedError):
        rw.restore(None)
