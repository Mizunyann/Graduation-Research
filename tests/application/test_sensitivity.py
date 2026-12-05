"""sensitivity 段階(application/sensitivity.py)のテスト。

予測と事後計算の中身は tests/application/test_projection.py で、処置変数の作り方は test_scenarios.py で
確かめている。ここでは、場合ごとに projection.project へ何を渡すか、fit.nc の目印の照合、書き出すものを確かめる。
projection.project と projection.interest_base は、渡されたものを記録する偽物に替える。
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from adapters.transforms.model_form import dummy_series, log100
from application import projection, scenarios, sensitivity
from application.ports import FittedModel
from core import accounting as ac
from core.period import quarters
from core.scenario import CENTER_SHARES, Destination
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from fakes import FakeTreatmentPlugin, scenario_sources

BASE = ac.InterestBase(1.0, 0.09, 0.9, 130.0, 120.0, 180.0, 70.0, 2.5, 80.0)
RECORD = {"e0": 2.0, "e1": -0.25, "tax_to_gdp": 0.125, "e_low": 1.1, "e_high": 2.9}
SETTINGS = sensitivity.Settings(
    shares_low={c: v * 0.5 for c, v in CENTER_SHARES.items()},
    shares_high={c: min(1.0, v * 1.5) for c, v in CENTER_SHARES.items()},
    first_weight=1.5,
    last_weight=0.5,
    supplementary_ratios=(0.284, 0.898),
    reference_elasticities=(1.2, 1.0),
)
SCIENCE_BUDGET = 1.44
NAMES = [
    "shares_low",
    "shares_high",
    "front_loaded",
    "supplementary_0.284",
    "supplementary_0.898",
    "elasticity_1.2",
    "elasticity_1",
    "elasticity_low",
    "elasticity_high",
    "var_only_debt",
    "no_clip_in_var",
    "same_holdings_as_a",
]


def _spec(name):
    return VariableSpec(name=name, label=name, role=Role.TREATMENT, form=Form.LOG100, seasonal=Seasonal.NONE, unit="兆円")


class _HistoryFit(FittedModel):
    """with_history で渡された値を覚える偽物。予測は projection.project の偽物が受け持つ。"""

    def __init__(self, replaced=None):
        self.replaced = replaced

    def with_history(self, values):
        return _HistoryFit(values)

    def simulate(self, futures, step_hook=None):
        raise NotImplementedError

    def diagnostics(self):
        return None

    def to_dataset(self):
        raise NotImplementedError


def _inputs():
    index = quarters("2025Q3", "2026Q2")
    levels = pd.DataFrame({"spend": [1.0, 1.0, 1.0, 1.0], "invest": [7.0, 7.0, 7.0, 7.0]}, index=index)
    plugins = [
        FakeTreatmentPlugin(_spec("spend"), levels["spend"]),
        FakeTreatmentPlugin(_spec("invest"), levels["invest"], destination=Destination.PUBLIC_INVESTMENT),
    ]
    return plugins, levels, scenario_sources()


def _main_treatment(plugins, levels, sources):
    """本体の treatment.csv の形(中心の割合と均等割り)。"""
    inputs = sensitivity.scenario_inputs.treatment_paths(
        scenarios.treatment_plugins(plugins),
        levels,
        sources,
        sensitivity.scenario_inputs.outlook_growth(sources),
        sensitivity.scenario_inputs.roadmap_items(sources),
        sensitivity.scenario_inputs.existing_frameworks(sources),
    )
    return scenarios.treatment_table(inputs)


def _dataset():
    """projection.project の偽物が返す、要約と bounds が通るだけの小さな Dataset。"""
    periods = ["2026Q3", "2026Q4"]
    shape = (2, 3, 2)
    q = ("scenario", "draw", "period")
    return xr.Dataset(
        {
            "level": (("scenario", "draw", "period", "variable"), np.ones((*shape, 1))),
            "boj_share_at_bound": (q, np.zeros(shape, dtype=bool)),
            "debt_to_gdp": (q, np.ones(shape)),
        },
        coords={"scenario": ["A", "B"], "draw": np.arange(3), "period": periods, "variable": ["policy_rate"]},
    )


DECOMPOSED: list = []
"""_run の中で projection.decompose_scenarios に渡された options(呼ぶたびに空にする)。"""


def _run(monkeypatch, names=(), fit_hash="abc", forecast_hash="abc"):
    DECOMPOSED.clear()
    plugins, levels, sources = _inputs()
    calls, written = [], {}

    def fake_project(fit, specs, case_levels, inputs, base, elasticity, log100_, dummy_series_, options):
        calls.append(
            {"fit": fit, "levels": case_levels, "inputs": inputs, "elasticity": elasticity, "options": options}
        )
        return _dataset()

    monkeypatch.setattr(projection, "interest_base", lambda levels, sources: BASE)
    monkeypatch.setattr(projection, "project", fake_project)

    def fake_decompose(fit, specs, case_levels, inputs, base, elasticity, log100_, dummy_series_, options):
        DECOMPOSED.append(options)
        return {"A": "parts A", "B": "parts B"}

    monkeypatch.setattr(projection, "decompose_scenarios", fake_decompose)
    monkeypatch.setattr(projection, "summarize", lambda ds, forms: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(projection, "bounds", lambda ds, lv: pd.DataFrame({"y": [1]}))
    monkeypatch.setattr(
        sensitivity,
        "debt_drivers",
        lambda *args: {name: pd.DataFrame({"x": [1]}) for name in sensitivity.DRIVER_TABLES},
    )

    def keep(kind):
        return lambda case, value: written.setdefault(case, {}).__setitem__(kind, value)

    outputs = sensitivity.Outputs(
        write_paths=keep("paths"),
        write_summary=keep("summary"),
        write_bounds=keep("bounds"),
        write_treatment=keep("treatment"),
        write_addon_annual=keep("addon_annual"),
        write_meta=keep("meta"),
        write_drivers=lambda case, name, table: written.setdefault(case, {}).__setitem__(name, table),
    )
    sensitivity.run(
        fit=_HistoryFit(),
        fit_hash=fit_hash,
        forecast_hash=forecast_hash,
        specs=[p.spec for p in plugins],
        plugins=plugins,
        levels=levels,
        sources=sources,
        exogenous=pd.DataFrame(),
        treatment=_main_treatment(plugins, levels, sources),
        elasticity_record=RECORD,
        data=pd.DataFrame(),
        settings=SETTINGS,
        science_budget=SCIENCE_BUDGET,
        input_hashes={"model.csv": "h"},
        log100=log100,
        dummy_series=dummy_series,
        outputs=outputs,
        names=names,
    )
    return calls, written, levels, plugins, sources


def test_runs_all_cases_in_order_with_meta(monkeypatch):
    calls, written, _, _, _ = _run(monkeypatch)
    assert list(written) == NAMES and len(calls) == len(NAMES)
    # 理由の確かめの経路は、VARだけの場合の予測と同じ1期ごとの処理(置き換えなし、切り詰めあり)を通す
    assert DECOMPOSED == [projection.ProjectionOptions(replace_debt_b=False)]
    meta = written["elasticity_1.2"]["meta"]
    assert meta["fit_sha256"] == "abc" and meta["case"] == "elasticity_1.2"
    assert meta["interest_base"]["holdings_floor"] == 80.0 and meta["inputs"] == {"model.csv": "h"}
    # VARだけの場合だけ、理由の確かめの表も書く
    assert set(written["var_only_debt"]) == {"paths", "summary", "bounds", "meta", *sensitivity.DRIVER_TABLES}
    assert not set(sensitivity.DRIVER_TABLES) & set(written["no_clip_in_var"])
    # 処置変数を替えた場合だけ、その値の内訳を書く
    assert {"treatment", "addon_annual"} <= set(written["shares_low"])
    assert "treatment" not in written["elasticity_low"]


def test_stops_when_fit_differs_from_forecast(monkeypatch):
    with pytest.raises(projection.FitMismatchError, match="forecast の記録"):
        _run(monkeypatch, fit_hash="abc", forecast_hash="xyz")


def test_selects_cases_by_name(monkeypatch):
    calls, written, _, _, _ = _run(monkeypatch, names=["no_clip_in_var", "shares_high"])
    assert list(written) == ["shares_high", "no_clip_in_var"]  # 決まった順で回す
    with pytest.raises(ValueError, match="知らない場合の名前"):
        _run(monkeypatch, names=["nope"])


def test_elasticity_cases_keep_ratio(monkeypatch):
    calls, _, _, _, _ = _run(monkeypatch)
    by_name = dict(zip(NAMES, calls))
    for name, total in [("elasticity_1.2", 1.2), ("elasticity_1", 1.0), ("elasticity_low", 1.1), ("elasticity_high", 2.9)]:
        e = by_name[name]["elasticity"]
        assert e.e0 + e.e1 == pytest.approx(total)
        assert e.e0 / e.e1 == pytest.approx(2.0 / -0.25)
        assert e.tax_to_gdp == 0.125
    # ほかの場合は推定した値のまま
    assert by_name["shares_low"]["elasticity"] == projection.Elasticity(2.0, -0.25, 0.125)


def test_options_cases(monkeypatch):
    calls, _, _, _, _ = _run(monkeypatch)
    by_name = dict(zip(NAMES, calls))
    assert by_name["var_only_debt"]["options"] == projection.ProjectionOptions(replace_debt_b=False)
    assert by_name["no_clip_in_var"]["options"] == projection.ProjectionOptions(clip_in_var=False)
    assert by_name["same_holdings_as_a"]["options"] == projection.ProjectionOptions(same_holdings_as_a=True)
    assert by_name["shares_low"]["options"] == projection.ProjectionOptions()


def test_shares_and_front_loaded_change_only_addon(monkeypatch):
    calls, written, _, _, _ = _run(monkeypatch)
    by_name = dict(zip(NAMES, calls))
    main = by_name["elasticity_1.2"]["inputs"].treatments
    for name in ("shares_low", "shares_high", "front_loaded"):
        treatments = by_name[name]["inputs"].treatments
        pd.testing.assert_frame_equal(treatments["A"], main["A"])  # 延長分は同じ
        assert not np.allclose(treatments["B"].to_numpy(), main["B"].to_numpy())
    low, high = written["shares_low"]["addon_annual"], written["shares_high"]["addon_annual"]
    assert (low.sum(axis=1) < high.sum(axis=1)).all()
    front = written["front_loaded"]["addon_annual"].sum(axis=1)
    assert front.iloc[0] > front.iloc[-1]  # 前の年度に厚い
    assert by_name["shares_low"]["fit"].replaced is None


def test_supplementary_raises_origin_and_common_quarters(monkeypatch):
    calls, written, levels, _, _ = _run(monkeypatch)
    by_name = dict(zip(NAMES, calls))
    main = by_name["elasticity_1.2"]["inputs"].treatments
    for ratio in (0.284, 0.898):
        name = f"supplementary_{ratio:g}"
        added = SCIENCE_BUDGET * ratio / 4
        call = by_name[name]
        # 2026Q2 の水準(levels)と、予測の最初のラグに用いる推定の結果の過去の値の両方を替える
        assert call["levels"].loc[pd.Period("2026Q2", "Q"), "spend"] == pytest.approx(1.0 + added)
        assert levels.loc[pd.Period("2026Q2", "Q"), "spend"] == 1.0  # 元の系列は変えない
        replaced = call["fit"].replaced
        assert list(replaced.columns) == ["spend"] and list(map(str, replaced.index)) == ["2026Q2"]
        assert replaced.iloc[0, 0] == pytest.approx(100 * np.log(1.0 + added))
        # 2026Q3〜2027Q1 も同じ額だけ高く、シナリオAはそれを出発点に伸ばす。公的固定資本形成と上乗せ分は変えない
        a, b = call["inputs"].treatments["A"], call["inputs"].treatments["B"]
        np.testing.assert_allclose(a["spend"].iloc[:3], main["A"]["spend"].iloc[:3] + added)
        np.testing.assert_allclose(a["spend"] / main["A"]["spend"], (1.0 + added) / 1.0)
        pd.testing.assert_series_equal(a["invest"], main["A"]["invest"])
        np.testing.assert_allclose(b["spend"] - a["spend"], main["B"]["spend"] - main["A"]["spend"])
        meta = written[name]["meta"]["changed"]
        assert meta["ratio"] == ratio and meta["supplementary"] == pytest.approx(SCIENCE_BUDGET * ratio)


def test_cases_need_one_industry_spending_plugin():
    plugins, levels, sources = _inputs()
    both = [plugins[0], FakeTreatmentPlugin(_spec("invest"), levels["invest"])]
    with pytest.raises(ValueError):
        sensitivity.cases(SETTINGS, both, levels, sources, _HistoryFit(), RECORD, SCIENCE_BUDGET, log100)


# ---------------------------------------------------------------------------
# VARだけの差が大きくなる理由の確かめ(debt_drivers)
# ---------------------------------------------------------------------------

COEF = {"spend": 0.004, "invest": 0.002}
"""偽の推定の結果で、処置変数の項の係数(予測と推定期間で同じ)。"""


class _DriverFit(FittedModel):
    """decompose・history_terms・coefficient_summary を、決まった係数で計算する偽物。

    予測では、債務残高の各期の変化を「定数項0.1 ＋ 係数 × 処置変数の値(モデルに入れる形)」とする。
    推定期間では、産業向け政府支出(spend)の項を「係数 × その期の値」とし、ほかの項は乱数で作る。
    """

    def __init__(self, history_index):
        self.history_index = history_index

    def simulate(self, futures, step_hook=None):
        raise NotImplementedError

    def diagnostics(self):
        return None

    def to_dataset(self):
        raise NotImplementedError

    def decompose(self, futures, step_hook=None):
        factors = ["constant", "treatment:spend", "treatment:invest"]
        out = {}
        for name, future in futures.items():
            parts = np.column_stack([np.full(len(future), 0.1)] + [COEF[g] * future[g].to_numpy() for g in COEF])
            path = 700.0 + np.cumsum(parts.sum(axis=1))
            out[name] = xr.Dataset(
                {
                    "start": ("variable", [700.0]),
                    "path": (("period", "variable"), path[:, None]),
                    "contribution": (("period", "variable", "factor"), parts[:, None, :]),
                },
                coords={"period": [str(q) for q in future.index], "variable": ["debt"], "factor": factors},
            )
        return out

    def history_terms(self, data):
        rng = np.random.default_rng(1)
        n = len(self.history_index)
        x = rng.normal(size=n) * 10.0
        other = rng.normal(size=(n, 2))
        spend = COEF["spend"] * x
        change = other.sum(axis=1) + spend + rng.normal(size=n) * 0.01
        return xr.Dataset(
            {
                "term": (("period", "variable", "factor"), np.column_stack([other, spend])[:, None, :]),
                "change": (("period", "variable"), change[:, None]),
                "treatment_value": (("period", "treatment"), np.column_stack([x, np.zeros(n)])),
            },
            coords={
                "period": [str(q) for q in self.history_index],
                "variable": ["debt"],
                "factor": ["constant", "own_lags", "treatment:spend"],
                "treatment": ["spend", "invest"],
            },
        )

    def coefficient_summary(self):
        return pd.DataFrame(
            {"equation": "debt", "factor": [f"treatment:{g}" for g in COEF], "mean": list(COEF.values()),
             "q05": 0.0, "q95": 0.0}
        )


def _driver_inputs():
    plugins, levels, sources = _inputs()
    specs = [
        VariableSpec(name="debt", label="debt", role=Role.ENDOGENOUS, form=Form.LOG100, seasonal=Seasonal.NONE,
                     unit="兆円"),
        *(p.spec for p in plugins),
    ]
    index = quarters("2026Q3", "2028Q2")
    a = pd.DataFrame({"spend": 1.0, "invest": 7.0}, index=index)
    b = a.copy()
    b.loc[index[3:], "spend"] = 2.0
    b.loc[index[3:], "invest"] = 7.5
    inputs = projection.ProjectionInputs(exogenous=pd.DataFrame(index=index), treatments={"A": a, "B": b})
    fit = _DriverFit(quarters("1994Q3", "2026Q2"))
    parts = fit.decompose(projection.futures(specs, inputs, log100, dummy_series))
    return fit, specs, plugins, inputs, parts


def test_debt_drivers_breakdown_splits_level_difference():
    fit, specs, plugins, inputs, parts = _driver_inputs()
    tables = sensitivity.debt_drivers(fit, specs, plugins, pd.DataFrame(), inputs, parts)
    assert list(tables) == list(sensitivity.DRIVER_TABLES)
    breakdown = tables[sensitivity.DRIVERS].set_index("factor")
    # 差は処置変数の項だけから来る(定数項は両シナリオで同じ)
    log_diff = {g: COEF[g] * 100 * np.log(inputs.treatments["B"][g] / inputs.treatments["A"][g]).sum() for g in COEF}
    assert breakdown.loc["constant", "contribution"] == pytest.approx(0.0)
    for g in COEF:
        assert breakdown.loc[f"treatment:{g}", "contribution"] == pytest.approx(log_diff[g])
    end = {sc: parts[sc]["path"][-1, 0].item() for sc in ("A", "B")}
    level_diff = float(np.exp(end["B"] / 100) - np.exp(end["A"] / 100))
    assert breakdown["yen"].sum() == pytest.approx(level_diff)
    addon = {"spend": 5 * 1.0, "invest": 5 * 0.5}
    for g in COEF:
        row = breakdown.loc[f"treatment:{g}"]
        assert row["addon_total"] == pytest.approx(addon[g])
        assert row["per_yen"] == pytest.approx(row["yen"] / addon[g])
    assert np.isnan(breakdown.loc["constant", "per_yen"])


def test_debt_drivers_refit_and_terms():
    fit, specs, plugins, inputs, parts = _driver_inputs()
    tables = sensitivity.debt_drivers(fit, specs, plugins, pd.DataFrame(), inputs, parts)
    terms = tables[sensitivity.DEBT_TERMS].set_index("factor")
    assert list(terms.columns) == list(sensitivity.DEBT_TERM_PERIODS)
    assert sensitivity.CHANGE in terms.index
    # 要因の項と残りの合計は、実際の変化に一致する
    factors = terms.drop(index=[sensitivity.CHANGE])
    np.testing.assert_allclose(factors.sum().to_numpy(), terms.loc[sensitivity.CHANGE].to_numpy())
    refit = tables[sensitivity.REFIT].set_index("case")["coefficient"]
    assert refit[sensitivity.POSTERIOR_MEAN] == pytest.approx(COEF["spend"])
    # 誤差が小さいので、求め直した係数は事後平均(偽物の係数)に近い
    assert refit[sensitivity.FULL_PERIOD] == pytest.approx(COEF["spend"], abs=1e-3)
    assert set(sensitivity.REFIT_EXCLUSIONS) <= set(refit.index)
    per = tables[sensitivity.DRIVERS].set_index("factor").loc["treatment:spend", "per_yen"]
    assert refit[sensitivity.BENCHMARK] == pytest.approx(COEF["spend"] / per)
    yearly = tables[sensitivity.YEARLY_CONTRIBUTIONS]
    assert yearly["share"].sum() == pytest.approx(100.0)
    assert yearly["year"].iloc[0] == 1994 and yearly["year"].iloc[-1] == 2026


def test_debt_drivers_rejects_term_not_proportional_to_value():
    fit, specs, plugins, inputs, parts = _driver_inputs()
    original = fit.history_terms

    def broken(data):
        ds = original(data)
        ds["term"].loc[{"factor": "treatment:spend"}] = ds["term"].sel(factor="treatment:spend") + 1.0
        return ds

    fit.history_terms = broken
    with pytest.raises(ValueError, match="求め直せない"):
        sensitivity.debt_drivers(fit, specs, plugins, pd.DataFrame(), inputs, parts)
