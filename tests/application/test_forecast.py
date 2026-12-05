"""forecast 段階(application/forecast.py)のテスト。

予測と事後計算の中身は tests/application/test_projection.py で確かめている。ここでは、推定し直しの手順、
収束しなかったときに止まること、書き出すものと meta.json の中身を確かめる。
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from adapters.transforms.model_form import dummy_series, log100
from application import forecast, projection
from application.validate import NotConvergedError, Setting
from core import accounting as ac
from core.dummies import DUMMIES
from core.hyperparams import Hyperparams
from core.period import quarters
from core.timeline import FORECAST
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from fakes import CONVERGED, FakeForecaster

HP = Hyperparams(1, 0, 0.05, 0.25)
BASE = ac.InterestBase(1.0, 0.09, 0.9, 130.0, 120.0, 180.0, 70.0, 2.5, 80.0)
ENDOGENOUS = {
    "real_gdp": (Form.LOG100, 143.0),
    "jgb10y": (Form.LEVEL, 2.5),
    "debt": (Form.LOG100, 1345.0),
    "boj_share": (Form.LEVEL, 37.0),
    "policy_rate": (Form.LEVEL, 0.75),
    "gdp_deflator": (Form.LOG100, 113.0),
    "neer": (Form.LEVEL, 68.0),
}
DIVERGED = CONVERGED.__class__(1.001, 1000.0, 1000.0, 3, 0.0)
SHORT = CONVERGED.__class__(1.02, 300.0, 300.0, 0, 0.0)


def _spec(name, role, form, dummy=False):
    return VariableSpec(name=name, label=name, role=role, form=form, seasonal=Seasonal.NONE, unit="兆円")


SPECS = [
    *(_spec(n, Role.ENDOGENOUS, f) for n, (f, _) in ENDOGENOUS.items()),
    _spec("oil", Role.EXOGENOUS, Form.LOG100),
    _spec("spend", Role.TREATMENT, Form.LOG100),
    _spec("invest", Role.TREATMENT, Form.LOG100),
    *(d.spec for d in DUMMIES),
]


def _data():
    index = quarters("2025Q1", "2026Q2")
    levels = pd.DataFrame({n: np.full(len(index), v) for n, (_, v) in ENDOGENOUS.items()}, index=index)
    levels["oil"], levels["spend"], levels["invest"] = 80.0, 1.0, 7.0
    model = levels.copy()
    for s in SPECS:
        if s.name in model and s.form is Form.LOG100:
            model[s.name] = 100 * np.log(levels[s.name])
    for d in DUMMIES:
        model[d.spec.name] = 0
    return model, levels


def _treatment():
    index = pd.MultiIndex.from_product([FORECAST, ["spend", "invest"]], names=["quarter", "variable"])
    addon = [0.0 if q < pd.Period("2027Q2", freq="Q") else a for q in FORECAST for a in (1.0, 0.5)]
    return pd.DataFrame({"extension": [1.0, 7.0] * len(FORECAST), "addon": addon}, index=index)


def _bvars(diagnostics):
    """目標と長さごとの偽物。diagnostics は Setting から収束の指標を返す関数。"""
    settings = [Setting(t, tune, draws) for t in (0.8, 0.9, 0.95) for tune, draws in ((1000, 3000), (2000, 6000))]
    return {s: FakeForecaster(spread=lambda hp: 0.1, diagnostics=lambda hp, s=s: diagnostics(s), n_draws=20)
            for s in settings}


def _run(diagnostics, monkeypatch):
    monkeypatch.setattr(projection, "interest_base", lambda levels, sources: BASE)
    model, levels = _data()
    written = {}
    outputs = forecast.Outputs(
        write_fit=lambda ds: written.setdefault("fit", ds) and "abc123",
        write_paths=lambda ds: written.__setitem__("paths", ds),
        write_summary=lambda t: written.__setitem__("summary", t),
        write_bounds=lambda t: written.__setitem__("bounds", t),
        write_meta=lambda m: written.__setitem__("meta", m),
    )
    bvars = _bvars(diagnostics)
    call = lambda: forecast.run(  # noqa: E731
        model, SPECS, levels, HP, bvars, pd.DataFrame({"oil": 80.0}, index=FORECAST), _treatment(),
        {"e0": 2.0, "e1": -0.25, "tax_to_gdp": 0.125}, {}, {"chains": 4, "draws": 3000, "tune": 1000, "seed": 2},
        {"model.csv": "m", "treatment.csv": "t"}, log100, dummy_series, outputs,
    )
    return call, written, bvars


def test_converged_run_writes_everything(monkeypatch):
    call, written, bvars = _run(lambda s: CONVERGED, monkeypatch)
    call()
    assert set(written) == {"fit", "paths", "summary", "bounds", "meta"}
    meta = written["meta"]
    assert meta["fit_sha256"] == "abc123"
    assert meta["hyperparams"] == {"p": 1, "q_g": 0, "lam": 0.05, "theta": 0.25}
    assert meta["setting"] == {"target_accept": 0.8, "tune": 1000, "draws": 3000}
    assert meta["diagnostics"]["converged"] is True and len(meta["attempts"]) == 1
    assert meta["interest_base"]["average_rate"] == 1.0
    assert meta["elasticity"] == {"e0": 2.0, "e1": -0.25, "tax_to_gdp": 0.125}
    assert meta["inputs"] == {"model.csv": "m", "treatment.csv": "t"}
    # 推定には全期間のデータとダミー変数を含む宣言を渡す
    data, hp = bvars[Setting(0.8, 1000, 3000)].calls[0]
    assert hp == HP and data.index[-1] == pd.Period("2026Q2", freq="Q")
    # B の債務残高は予算の制約で置き換わり、上乗せ分がある期から A と違う
    level = written["paths"]["level"]
    gap = written["paths"]["gap"].sel(period="2027Q2")
    np.testing.assert_allclose(
        level.sel(scenario="B", variable="debt", period="2027Q2") - level.sel(scenario="A", variable="debt", period="2027Q2"), gap
    )
    assert set(written["summary"]["scenario"]) == {"A", "B", "B-A"}
    assert list(written["bounds"].columns) == list(projection.BOUNDS_COLUMNS)


def test_divergence_raises_target_and_short_chains_get_longer(monkeypatch):
    """0.8 で発散 → 0.9 で発散なしだが ESS 不足 → 0.9 の長いほうで推定し直して用いる。"""
    table = {Setting(0.8, 1000, 3000): DIVERGED, Setting(0.9, 1000, 3000): SHORT}
    call, written, bvars = _run(lambda s: table.get(s, CONVERGED), monkeypatch)
    call()
    meta = written["meta"]
    assert [(a["target_accept"], a["draws"]) for a in meta["attempts"]] == [(0.8, 3000), (0.9, 3000), (0.9, 6000)]
    assert meta["setting"] == {"target_accept": 0.9, "tune": 2000, "draws": 6000}
    assert [a["converged"] for a in meta["attempts"]] == [False, False, True]
    assert not bvars[Setting(0.95, 1000, 3000)].calls


def test_not_converged_writes_fit_and_meta_then_stops(monkeypatch):
    """組を増やしても目安を満たさなければ、fit.nc と meta.json だけを書いて止める。"""
    call, written, _ = _run(lambda s: SHORT, monkeypatch)
    with pytest.raises(NotConvergedError, match="予測はしない"):
        call()
    assert set(written) == {"fit", "meta"}
    assert written["meta"]["diagnostics"]["converged"] is False
    assert written["meta"]["setting"] == {"target_accept": 0.8, "tune": 2000, "draws": 6000}


def test_divergence_at_last_target_stops(monkeypatch):
    call, written, _ = _run(lambda s: DIVERGED, monkeypatch)
    with pytest.raises(NotConvergedError):
        call()
    assert [a["target_accept"] for a in written["meta"]["attempts"]] == [0.8, 0.9, 0.95]


class _CoefficientFit:
    def coefficient_summary(self):
        return pd.DataFrame({"equation": ["real_gdp"], "factor": ["own_lags"], "mean": [0.9], "q05": [0.8],
                             "q95": [1.0]})


def _parts():
    periods = ["2026Q3", "2026Q4"]
    variables = ["real_gdp", "debt"]
    factors = ["constant", "step_hook"]
    return {
        s: xr.Dataset(
            {
                "start": ("variable", [1.0, 2.0]),
                "path": (("period", "variable"), np.full((2, 2), k + 3.0)),
                "contribution": (("period", "variable", "factor"), np.full((2, 2, 2), k + 0.5)),
            },
            coords={"period": periods, "variable": variables, "factor": factors},
        )
        for k, s in enumerate(("A", "B"))
    }


def _run_drivers(monkeypatch, fit_hash="abc", forecast_hash="abc"):
    monkeypatch.setattr(projection, "interest_base", lambda levels, sources: BASE)
    received = {}

    def fake_decompose(fit, specs, levels, inputs, base, elasticity, log100_, dummy_series_, options=None):
        received.update(specs=specs, inputs=inputs, elasticity=elasticity, options=options)
        return _parts()

    monkeypatch.setattr(projection, "decompose_scenarios", fake_decompose)
    _, levels = _data()
    written = {}
    outputs = forecast.DriverOutputs(
        write_table=lambda name, t: written.__setitem__(name, t),
        write_meta=lambda m: written.__setitem__("meta", m),
    )
    forecast.run_drivers(
        _CoefficientFit(), fit_hash, forecast_hash, [s for s in SPECS if not s.is_dummy], levels,
        pd.DataFrame({"oil": 80.0}, index=FORECAST), _treatment(), {"e0": 2.0, "e1": -0.25, "tax_to_gdp": 0.125},
        {}, log100, dummy_series, outputs,
    )
    return written, received


def test_run_drivers_writes_tables_for_every_variable(monkeypatch):
    written, received = _run_drivers(monkeypatch)
    assert set(written) == {*forecast.DRIVER_TABLES, "meta"}
    assert written["meta"] == {"fit_sha256": "abc"}
    # 本体の予測と同じ1期ごとの処理(既定の切り替え)と、推定した税収弾性値を用いる
    assert received["options"] is None
    assert received["elasticity"] == projection.Elasticity(e0=2.0, e1=-0.25, tax_to_gdp=0.125)
    drivers = written[forecast.DRIVERS]
    assert list(drivers.columns) == ["scenario", "period", "variable", "factor", "contribution"]
    assert len(drivers) == 2 * 2 * 2 * 2 and set(drivers["factor"]) == {"constant", "step_hook"}
    paths = written[forecast.DRIVER_PATHS]
    assert list(paths.columns) == ["scenario", "period", "variable", "start", "path"]
    assert paths.set_index(["scenario", "period", "variable"]).loc[("B", "2026Q3", "debt"), "start"] == 2.0
    assert written[forecast.DRIVER_COEFFICIENTS]["mean"].tolist() == [0.9]


def test_run_drivers_stops_when_fit_differs_from_forecast(monkeypatch):
    with pytest.raises(projection.FitMismatchError):
        _run_drivers(monkeypatch, forecast_hash="xyz")
