"""report 段階(application/report.py)のテスト。

予測の結果は、projection.make_dataset と同じ形の小さな Dataset を乱数で作り、projection.summarize と
projection.bounds を通して summary.csv・bounds.csv の形にする。本物と同じ形の表から図表を作れるかと、
照合・組ごとの計算・表の値の取り出しが正しいかを確かめる。見た目は確かめない。
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from application import projection, report, sensitivity
from core.period import fiscal_years
from core.timeline import COMMON, FORECAST, FULL_SAMPLE
from core.variable_spec import Form, Role, Seasonal, VariableSpec

ENDOGENOUS = {
    "real_gdp": (Form.LOG100, 150.0),
    "jgb10y": (Form.LEVEL, 2.0),
    "debt": (Form.LOG100, 1300.0),
    "strategic_capex": (Form.LOG100, 5.0),
    "boj_share": (Form.LEVEL, 40.0),
    "policy_rate": (Form.LEVEL, 0.5),
    "cpi": (Form.LOG100, 110.0),
    "gdp_deflator": (Form.LOG100, 110.0),
    "neer": (Form.LOG100, 80.0),
}
SPECS = [
    VariableSpec(name, name, Role.ENDOGENOUS, form, Seasonal.NONE, "%" if form is Form.LEVEL else "兆円")
    for name, (form, _) in ENDOGENOUS.items()
] + [
    VariableSpec(t, t, Role.TREATMENT, Form.LOG100, Seasonal.NONE, "兆円")
    for t in ("industry_spending", "public_investment")
] + [VariableSpec("foreign_gdp", "foreign_gdp", Role.EXOGENOUS, Form.LOG100, Seasonal.NONE, "指数")]
FORMS = {spec.name: spec.form for spec in SPECS}
HP = {"p": 1, "q_g": 0, "lam": 0.05, "theta": 0.25}
OTHER_HP = {"p": 1, "q_g": 2, "lam": 0.2, "theta": 0.25}
PERIODS = [str(p) for p in FORECAST]
YEARS = [2027, 2028, 2029, 2030, 2031]
DRAWS = 40
CASES = ["shares_low", "elasticity_1.2", "var_only_debt"]
BASE = {
    "average_rate": 0.8,
    "refinancing_share": 0.09,
    "current_account_ratio": 0.9,
    "bills": 130.0,
    "fiscal_loans": 120.0,
    "fx_reserves": 180.0,
    "exchange_rate": 70.0,
    "fx_yield": 2.5,
    "holdings_floor": 85.0,
}


def dataset(seed=0):
    """projection.make_dataset と同じ変数と次元を持つ Dataset。"""
    rng = np.random.default_rng(seed)
    q = ("scenario", "draw", "period")
    fy = ("scenario", "draw", "fiscal_year")
    shape_q, shape_fy = (2, DRAWS, len(PERIODS)), (2, DRAWS, len(YEARS))
    level = np.stack([base * rng.uniform(0.8, 1.2, shape_q) for _, base in ENDOGENOUS.values()], axis=-1)
    data = {"level": (("scenario", "draw", "period", "variable"), level)}
    data["boj_share_at_bound"] = (q, rng.uniform(size=shape_q) < 0.1)
    for name in projection.QUARTERLY:
        data[name] = (q, rng.uniform(1, 2, shape_q))
    for name in projection.FISCAL_YEAR:
        data[name] = (fy, rng.uniform(-1, 3, shape_fy))
    for name in projection.GAP:
        data[name] = (("draw", "period"), rng.uniform(0, 5, shape_q[1:]))
    for name in (*(f"{g}_fy" for g in projection.GAP), "tax_return_share_fy"):
        data[name] = (("draw", "fiscal_year"), rng.uniform(0, 50, shape_fy[1:]))
    coords = {
        "scenario": list(projection.SCENARIOS),
        "draw": np.arange(DRAWS),
        "period": PERIODS,
        "fiscal_year": YEARS,
        "variable": list(ENDOGENOUS),
    }
    return xr.Dataset(data, coords=coords)


TREATMENT_BASE = {"industry_spending": 1.0, "public_investment": 7.5}


def levels():
    rng = np.random.default_rng(1)
    bases = {**{name: base for name, (_, base) in ENDOGENOUS.items()}, **TREATMENT_BASE}
    return pd.DataFrame(
        {name: base * rng.uniform(0.9, 1.1, len(FULL_SAMPLE)) for name, base in bases.items()},
        index=FULL_SAMPLE,
    )


def treatment():
    """treatment.csv と同じ形。延長分は期ごとに少しずつ増やし、上乗せ分は2027年度から入れる。"""
    rows = []
    for name, base in TREATMENT_BASE.items():
        for k, q in enumerate(FORECAST):
            addon = 0.0 if q in COMMON else base * 1.2
            rows.append({"quarter": q, "variable": name, "extension": base * (1 + 0.01 * k), "addon": addon})
    return pd.DataFrame(rows).set_index(["quarter", "variable"])


def addon(scale=1.0):
    return pd.DataFrame(
        {"industry_spending": [5.0 * scale] * 5, "public_investment": [1.9 * scale] * 5},
        index=pd.Index(YEARS, name="fiscal_year"),
    )


def result(seed=0, meta=None, with_paths=False, addon_annual=None, treatment=None):
    ds = dataset(seed)
    summary = projection.summarize(ds, FORMS)
    summary["period"] = summary["period"].astype(str)
    return report.ProjectionResults(
        summary=summary,
        bounds=projection.bounds(ds, levels()),
        meta=meta,
        paths=ds if with_paths else None,
        addon_annual=addon_annual,
        treatment=treatment,
    )


def forecast_meta():
    return {
        "fit_sha256": "abc",
        "hyperparams": dict(HP),
        "attempts": [
            {
                "target_accept": 0.8,
                "tune": 1000,
                "draws": 3000,
                "max_rhat": 1.004,
                "min_ess_bulk": 1335.0,
                "min_ess_tail": 1824.0,
                "divergences": 0,
                "max_depth_share": 0.0,
                "converged": True,
            }
        ],
        "interest_base": dict(BASE),
        "elasticity": {"e0": 2.0, "e1": -0.25, "tax_to_gdp": 0.125},
    }


def case_meta(name):
    changed = {"e": 1.2} if name.startswith("elasticity_") else {}
    return {"fit_sha256": "abc", "case": name, "changed": changed, "interest_base": dict(BASE),
            "elasticity": {"e0": 1.2, "e1": 0.0, "tax_to_gdp": 0.125}}


def validate_results():
    target_rows = []
    for hp, method in ((HP, "bvar"), (OTHER_HP, "bvar"), (HP, "rw")):
        for h in (1, 2, 3):
            target_rows.append({"period_kind": "test", **hp, "origin": "2021Q4", "horizon": h, "variable": "jgb10y",
                                "method": method, "crps": 0.1, "error": 0.1 * h if hp is HP and method == "bvar" else 9.0,
                                "covered": True, "fingerprint": "f"})
    quantiles = []
    for kind, origin, variables in (("test", "2021Q4", ["jgb10y"]), ("selection", "2012Q4", list(report.TARGETS))):
        for hp in (HP, OTHER_HP):
            for variable in variables:
                base = 100 * np.log(ENDOGENOUS[variable][1]) if FORMS[variable] is Form.LOG100 else 1.0
                for h in (1, 2):
                    qs = {f"q{q:02d}": base + (q - 50) / 100 for q in (5, 10, 25, 50, 75, 90, 95)}
                    quantiles.append({"period_kind": kind, **hp, "origin": origin, "horizon": h,
                                      "variable": variable, **qs})
    diagnostics = pd.DataFrame(
        [{"period_kind": kind, "max_rhat": 1.002, "min_ess_bulk": 900.0, "min_ess_tail": 1000.0, "divergences": 0,
          "max_depth_share": 0.0} for kind in ("selection", "selection", "test")]
    )
    candidate = {**HP, "purposes": ["rank:2段階目", "score_diff"], "round": 1,
                 "scores": {"1": 0.98, "11": 0.97}, "width": 0.01}
    diff = {"case": "no_rerun", **HP, "before": 0.981, "after": 0.98, "difference": 0.001, "width": 0.01}
    check = {
        "seeds": [1, 11],
        "add_factor": 2.0,
        "thresholds": {"1段階目": 0.02, "2段階目": 0.018},
        "candidates": [candidate],
        "cases": [{"case": "no_rerun", "checked": True}, {"case": "divergence_only", "checked": False}],
        "score_diff": [{**diff, "ok": True}],
        "selection": [{"case": "no_rerun", "stage": "2段階目", "original": HP, "before": HP, "ok": True}],
        "draws": [{"stage": "2段階目", "seed": s, "best": HP, "ok": True} for s in (1, 11)],
        "score_diff_only_best": [],
        "seed_reruns": [{**diff, "seed": 11}],
        "redo": False,
    }
    return report.ValidateResults(
        test_summary=pd.DataFrame(
            [{"variable": v, "horizons": h, "n": 18, "relative_crps": 0.9, "relative_rmse": 1.1, "coverage_90": 1.0}
             for v in reversed(list(ENDOGENOUS)) for h in ("1-4", "5-8", "9-18")]
        ),
        selection=pd.DataFrame(
            [{"stage": "2段階目", **hp, "real_gdp": 1.0, "jgb10y": 1.2, "debt": 0.8, "score": 1.0, "chosen": hp is HP}
             for hp in (HP, OTHER_HP)]
        ),
        selected=dict(HP),
        scores=pd.DataFrame(target_rows),
        quantiles=pd.DataFrame(quantiles),
        diagnostics=diagnostics,
        rejected_diagnostics=diagnostics.iloc[:1],
        check=check,
        **driver_results(),
    )


DRIVER_ORIGINS = ("2021Q4", "2025Q4")
DRIVER_FACTORS = ("constant", "own_lags", *(f"lags:{v}" for v in ENDOGENOUS), "treatment:industry_spending",
                  "treatment:public_investment", "dummies")


def driver_results():
    """drivers.csv・driver_paths.csv・driver_coefficients.csv と同じ形の表。2021Q4は2期、2025Q4は1期。

    どの寄与も1とする(ほかの変数のラグは、自分の式では0)。経路は寄与の合計だけ1期ごとに動く。
    """
    drivers, paths, coefficients = [], [], []
    for origin, periods in zip(DRIVER_ORIGINS, (["2022Q1", "2022Q2"], ["2026Q1"])):
        for variable in ENDOGENOUS:
            step = sum(0.0 if f == f"lags:{variable}" else 1.0 for f in DRIVER_FACTORS)
            for k, period in enumerate(periods, start=1):
                for factor in DRIVER_FACTORS:
                    value = 0.0 if factor == f"lags:{variable}" else 1.0
                    drivers.append({"origin": origin, "period": period, "variable": variable,
                                    "factor": factor, "contribution": value})
                paths.append({"origin": origin, "period": period, "variable": variable, "start": 10.0,
                              "path": 10.0 + step * k, "actual": 10.0 + 0.5 * k})
            for factor in ("own_lags", "treatment:industry_spending", "treatment:public_investment",
                           "exogenous:foreign_gdp"):
                coefficients.append({"origin": origin, "equation": variable, "factor": factor,
                                     "mean": 0.5, "q05": 0.25, "q95": 0.75})
    return {"drivers": pd.DataFrame(drivers), "driver_paths": pd.DataFrame(paths),
            "driver_coefficients": pd.DataFrame(coefficients)}


def debt_drivers():
    """sensitivity.debt_drivers と同じ形の4つの表。債務残高の式の「ほかの変数のラグ：債務残高」の行も入れる。"""
    factors = ["constant", "own_lags", "lags:debt", "lags:real_gdp", "treatment:industry_spending",
               "treatment:public_investment"]
    breakdown = pd.DataFrame(
        {"factor": factors, "contribution": [0.0, -0.5, 0.0, 0.25, 4.0, 0.5],
         "yen": [0.0, -5.0, 0.0, 2.5, 40.0, 5.0],
         "addon_total": [np.nan] * 4 + [10.0, 5.0], "per_yen": [np.nan] * 4 + [4.0, 1.0]}
    )
    periods = list(sensitivity.DEBT_TERM_PERIODS)
    terms = pd.DataFrame({"factor": factors + ["residual", "change"], **{p: 0.25 for p in periods}})
    yearly = pd.DataFrame({"year": [2022, 2023], "mean": [60.0, 70.0], "contribution": [30.0, 70.0],
                           "share": [30.0, 70.0]})
    refit = pd.DataFrame({"case": ["posterior_mean", "full", *sensitivity.REFIT_EXCLUSIONS, "benchmark"],
                          "coefficient": [0.004, 0.0041, 0.002, 0.003, 0.003, 0.001]})
    return {sensitivity.DRIVERS: breakdown, sensitivity.DEBT_TERMS: terms,
            sensitivity.YEARLY_CONTRIBUTIONS: yearly, sensitivity.REFIT: refit}


def test_debt_driver_tables_drop_zero_and_own_rows(outputs):
    tables, _ = outputs
    drivers = tables["sensitivity/var_only_debt/drivers"].table
    assert drivers["要因"].tolist() == ["自分のラグ", "ほかの変数のラグ：real_gdp", "処置変数：industry_spending",
                                       "処置変数：public_investment", "合計"]
    assert drivers.iloc[-1]["兆円に直した寄与"] == pytest.approx(42.5)
    per_yen = tables["sensitivity/var_only_debt/per_yen"].table
    assert per_yen["処置変数"].tolist() == ["industry_spending", "public_investment"]
    assert per_yen["上乗せ分1円あたり(円)"].tolist() == [4.0, 1.0]
    terms = tables["sensitivity/var_only_debt/debt_terms"].table
    assert "ほかの変数のラグ：debt" not in terms["要因"].tolist()
    assert terms["要因"].tolist()[-2:] == ["項で説明できない残り", "実際の変化"]
    # 論文の幅に収めるため、「区分：名前」を区分の見出しの行に分けて書く(表9.1・9.3)
    assert tables["sensitivity/var_only_debt/drivers"].row_groups == "要因"
    assert tables["sensitivity/var_only_debt/debt_terms"].row_groups == "要因"
    assert all(top.endswith("〜") for top, _ in tables["sensitivity/var_only_debt/debt_terms"].groups.values())
    refit = tables["sensitivity/var_only_debt/refit"].table
    assert refit["求め方"].tolist()[2] == "求め直した値(2022〜2025年を外す)"
    assert refit["求め方"].tolist()[-1] == "会計上の関係に当たる目安"


SCENARIO_FACTORS = ("constant", "own_lags", "lags:real_gdp", "lags:cpi", "treatment:industry_spending", "step_hook")


def scenario_drivers():
    """forecast --drivers と同じ形の3つの表。2期。シナリオBの値は、Aの値に要因ごとの差を足したもの。

    差は、実質GDPで own_lags −0.5、lags:cpi −1.0、treatment:industry_spending −0.25(1期あたり)、
    消費者物価指数で treatment:industry_spending +2.0、step_hook +0.1。定数項は両シナリオで同じ。
    """
    periods = ["2031Q4", "2032Q1"]
    gaps = {
        "real_gdp": {"own_lags": -0.5, "lags:cpi": -1.0, "treatment:industry_spending": -0.25},
        "cpi": {"treatment:industry_spending": 2.0, "step_hook": 0.1},
        "debt": {"treatment:industry_spending": 1.0},
    }
    rows, paths = [], []
    for variable, gap in gaps.items():
        start = 100.0
        for scenario in ("A", "B"):
            level = start
            for period in periods:
                for factor in SCENARIO_FACTORS:
                    value = 0.3 + (gap.get(factor, 0.0) if scenario == "B" else 0.0)
                    if factor == "lags:real_gdp" and variable == "real_gdp":
                        value = 0.0
                    rows.append({"scenario": scenario, "period": period, "variable": variable, "factor": factor,
                                 "contribution": value})
                    level += value
                paths.append({"scenario": scenario, "period": period, "variable": variable, "start": start,
                              "path": level})
    coefficients = pd.DataFrame(
        [{"equation": e, "factor": f, "mean": 0.001, "q05": -0.002, "q95": 0.004}
         for e in ("real_gdp", "cpi", "debt")
         for f in ("own_lags", "lags:cpi", "lags:real_gdp", "treatment:industry_spending", "treatment:public_investment")
         if not (e == "cpi" and f == "lags:cpi") and not (e == "real_gdp" and f == "lags:real_gdp")]
    )
    return {"drivers": pd.DataFrame(rows), "driver_paths": pd.DataFrame(paths), "driver_coefficients": coefficients}


def test_scenario_drivers_table(outputs):
    tables, _ = outputs
    table = tables["forecast/scenario_drivers"].table.set_index("要因")
    # 差が0の要因(定数項、どちらの式でも0の lags:real_gdp)は除く
    assert table.index.tolist() == [
        "自分のラグ", "ほかの変数のラグ：cpi", "処置変数：industry_spending",
        "置き換えと切り詰め",
        "合計(誤差を0にした経路の差)", "差の分布の中央値(B ÷ A − 1、%)",
    ]
    assert table.loc["ほかの変数のラグ：cpi", "real_gdp"] == pytest.approx(-2.0)
    assert table.loc["処置変数：industry_spending", "cpi"] == pytest.approx(4.0)
    assert table.loc["合計(誤差を0にした経路の差)", "real_gdp"] == pytest.approx(-3.5)
    assert table.loc["合計(誤差を0にした経路の差)", "cpi"] == pytest.approx(4.2)
    summary = result(0).summary
    median = summary[(summary["indicator"] == "cpi_pct") & (summary["scenario"] == "B-A")
                     & (summary["period"] == "2032Q1")]["q50"].item()
    assert table.loc["差の分布の中央値(B ÷ A − 1、%)", "cpi"] == pytest.approx(median)
    coefficients = tables["forecast/scenario_driver_coefficients"].table
    assert list(zip(coefficients["式"], coefficients["係数"])) == [
        ("real_gdp", "処置変数：industry_spending"),
        ("real_gdp", "処置変数：public_investment"),
        ("real_gdp", "ほかの変数のラグ：cpi"),
        ("cpi", "処置変数：industry_spending"),
        ("cpi", "処置変数：public_investment"),
        ("cpi", "自分のラグ"),
    ]


def test_check_stops_without_or_with_stale_scenario_drivers():
    main = result(0, forecast_meta(), with_paths=True, addon_annual=addon(), treatment=treatment())
    with pytest.raises(report.ReportMismatchError, match="forecast --drivers を実行"):
        run_report(forecast=main)
    stale = replace(main, drivers=scenario_drivers(), drivers_meta={"fit_sha256": "old"})
    with pytest.raises(report.ReportMismatchError, match="forecast --drivers を回し直す"):
        run_report(forecast=stale)


def test_stops_without_debt_driver_tables():
    cases = {
        name: result(k + 1, case_meta(name), addon_annual=addon(0.5) if name == "shares_low" else None)
        for k, name in enumerate(CASES)
    }
    with pytest.raises(report.ReportMismatchError, match="理由の確かめ"):
        run_report(cases=cases)


def coefficient(coef):
    return {"coef": coef, "se": 0.4, "t": coef / 0.4, "p": 0.05}


ELASTICITY = {
    "first_year": 1996,
    "last_year": 2025,
    "e0": 2.0,
    "e1": -0.25,
    "e": 1.75,
    "se_e": 0.45,
    "interval": 0.95,
    "e_low": 0.85,
    "e_high": 2.65,
    "nobs": 30,
    "df_resid": 24,
    "r_squared": 0.6,
    "coefficients": {"const": coefficient(0.0), "e0": coefficient(2.0), "e1": coefficient(-0.25),
                     "tax_hike_2014": coefficient(0.09)},
    "tax_to_gdp_year": 2025,
    "tax_to_gdp": 0.125,
    "checks": {
        "test_e": {"zero": {"t": 4.5, "p": 0.0001}, "one": {"t": 2.3, "p": 0.03}},
        "corr_e0_e1": -0.43,
        "leave_one_out": {str(y): {"nobs": 29, "e0": coefficient(2.0), "e1": coefficient(-0.2)} for y in (1996, 1997)},
        "excluded": [{"years": [2008, 2009], "nobs": 28, "e0": coefficient(1.8), "e1": coefficient(-0.3)}],
        "autocorrelation": {"durbin_watson": 1.95, "breusch_godfrey": [{"lags": 1, "lm": 0.01, "p": 0.9}]},
        "without_e1": {"nobs": 30, "e0": coefficient(2.1)},
        "halves": [
            {"first_year": 1996, "last_year": 2010, "nobs": 15, "e0": coefficient(3.2), "e1": coefficient(-0.2)},
            {"first_year": 2011, "last_year": 2025, "nobs": 15, "e0": coefficient(0.7), "e1": coefficient(-0.5)},
        ],
    },
}
MARKET = pd.DataFrame({"5年": [1.9, 1.937], "15年": [3.2, 3.271]}, index=pd.PeriodIndex(["2026-06-29", "2026-06-30"], freq="D"))


def run_report(**overrides):
    tables, figures = {}, {}
    kwargs = {
        "specs": SPECS,
        "levels": levels(),
        "validate": validate_results(),
        "elasticity_record": ELASTICITY,
        "forecast": replace(
            result(0, forecast_meta(), with_paths=True, addon_annual=addon(), treatment=treatment()),
            drivers=scenario_drivers(),
            drivers_meta={"fit_sha256": forecast_meta()["fit_sha256"]},
        ),
        "cases": {
            name: replace(
                result(k + 1, case_meta(name), addon_annual=addon(0.5) if name == "shares_low" else None),
                drivers=debt_drivers() if name == "var_only_debt" else None,
            )
            for k, name in enumerate(CASES)
        },
        "case_names": CASES,
        "market_rates": MARKET,
        "outputs": report.Outputs(
            write_table=lambda t: tables.__setitem__(t.name, t),
            plot_bands=lambda f: figures.__setitem__(f.name, f),
            plot_intervals=lambda f: figures.__setitem__(f.name, f),
        ),
    }
    kwargs.update(overrides)
    report.run(**kwargs)
    return tables, figures


@pytest.fixture(scope="module")
def outputs():
    return run_report()


def test_writes_every_table_without_missing_values(outputs):
    tables, figures = outputs
    for name in (
        "validate/accuracy",
        "validate/selection",
        "validate/convergence",
        "validate/seed_scores",
        "validate/seed_summary",
        "validate/jgb10y_bias",
        "validate/driver_drift",
        "validate/drivers_real_gdp",
        "validate/drivers_debt",
        "validate/drivers_lags",
        "validate/driver_coefficients",
        "tax_elasticity/coefficients",
        "tax_elasticity/robustness",
        "forecast/real_gdp",
        "forecast/real_gdp_pct",
        "forecast/interest_fy",
        "forecast/interest_to_gdp_fy",
        "forecast/interest_parts",
        "forecast/decomposition",
        "forecast/boj_holdings",
        "forecast/jgb10y_checks",
        "forecast/jgb10y_market",
        "forecast/convergence",
        "forecast/treatment_fy",
        "forecast/scenario_drivers",
        "forecast/scenario_driver_coefficients",
        "sensitivity/var_only_debt/debt",
        "sensitivity/debt_to_gdp",
        "sensitivity/real_gdp_pct",
        "sensitivity/decomposition",
        "sensitivity/addon_annual",
    ):
        assert name in tables, name
    for table in tables.values():
        assert not table.table.isna().any().any(), table.name
    assert "sensitivity/shares_low/convergence" not in tables  # 推定し直さない感度分析にはない
    assert set(figures) == {
        "validate/jgb10y",
        "validate/selection",
        "forecast/scenarios",
        "forecast/differences",
        "forecast/scenarios_other",
        "forecast/differences_other",
        "forecast/hypothesis",
        "forecast/hypothesis_differences",
        "forecast/bounds",
        "sensitivity/differences_1",
        "sensitivity/differences_2",
    }


def test_check_stops_on_mismatch():
    with pytest.raises(report.ReportMismatchError, match="足りない"):
        run_report(case_names=[*CASES, "no_clip_in_var"])
    stale = {name: result(1, {**case_meta(name), "fit_sha256": "old"}) for name in CASES}
    with pytest.raises(report.ReportMismatchError, match="違う推定の結果"):
        run_report(cases=stale)
    other = replace(validate_results(), selected=dict(OTHER_HP))
    with pytest.raises(report.ReportMismatchError, match="ハイパーパラメータ"):
        run_report(validate=other)


def test_scenario_table_takes_values_from_summary(outputs):
    tables, _ = outputs
    table = tables["forecast/interest_fy"].table
    summary = result(0).summary
    rows = summary[(summary["indicator"] == "interest_fy")].set_index(["scenario", "period"])
    assert table["期"].tolist() == [f"{y}年度" for y in YEARS]
    assert table.loc[0, "A 中央値"] == rows.loc[("A", "2027"), "q50"]
    assert table.loc[4, "B-A 95%点"] == rows.loc[("B-A", "2031"), "q95"]
    assert table.loc[0, "正である確率(%)"] == pytest.approx(rows.loc[("B-A", "2027"), "p_positive"] * 100)
    assert len(tables["forecast/jgb10y"].table) == len(PERIODS)  # 四半期の指標は予測期間のすべての期


def test_scenario_table_folds_header_by_scenario(outputs):
    tables, _ = outputs
    groups = tables["forecast/interest_fy"].groups
    assert groups["A 中央値"] == ("シナリオA", "中央値")
    assert groups["B 5%点"] == ("シナリオB", "5%点")
    assert groups["B-A 95%点"] == ("差(B-A)", "95%点")
    assert groups["正である確率(%)"] == ("正である", "確率(%)")
    assert "期" not in groups


def test_diff_table_shows_point_difference_of_level_variable(outputs):
    tables, _ = outputs
    table = tables["forecast/jgb10y_diff"].table
    level = tables["forecast/jgb10y"].table
    assert list(table.columns) == ["期", "B-A 中央値", "B-A 5%点", "B-A 95%点", "正である確率(%)"]
    for column in table.columns[1:]:
        assert table[column].tolist() == level[column].tolist()
    assert "forecast/real_gdp_diff" not in tables  # 自然対数の100倍の変数は *_pct で示す


def test_interest_parts_groups_rows_by_part(outputs):
    tables, _ = outputs
    table = tables["forecast/interest_parts"]
    assert table.row_groups == "年度"
    assert "内訳" not in table.table.columns
    assert all("：" in v and v.endswith("年度") for v in table.table["年度"])
    assert table.groups["A 中央値"] == ("シナリオA", "中央値")


def test_boj_holdings_multiply_each_draw_before_quantiles(outputs):
    tables, _ = outputs
    table = tables["forecast/boj_holdings"].table
    level = dataset(0)["level"].sel(scenario="B", period="2028Q1")
    holdings = level.sel(variable="boj_share").to_numpy() / 100 * level.sel(variable="debt").to_numpy()
    row = table.set_index("期").loc["2028Q1"]
    assert row["B 中央値"] == pytest.approx(np.median(holdings))
    assert row["日銀の見通し"] == "430〜440兆円程度"


def test_forward_rate():
    assert report.forward_rate(2.0, 2.0) == pytest.approx(2.0)
    assert report.forward_rate(1.937, 3.271) == pytest.approx(3.9445, abs=1e-4)


def test_jgb10y_checks(outputs):
    tables, _ = outputs
    market = tables["forecast/jgb10y_market"].table.set_index("項目")["値"]  # 項目を縦に並べる
    assert market["5年物の金利(2026-06-30)(%)"] == 1.937
    lv = levels().loc[pd.Period("2026Q2", "Q")]
    assert market["長短金利差の実績(2026Q2)(%ポイント)"] == pytest.approx(lv["jgb10y"] - lv["policy_rate"])
    checks = tables["forecast/jgb10y_checks"].table.set_index("項目")
    level = dataset(0)["level"].sel(scenario="A", period="2032Q1")
    spread = level.sel(variable="jgb10y").to_numpy() - level.sel(variable="policy_rate").to_numpy()
    assert checks.loc["長短金利差(2032Q1)(%ポイント)", "A 中央値"] == pytest.approx(np.median(spread))
    assert "r − g(2031年度)(%ポイント)" in checks.index


def test_validate_tables_use_selected_candidate(outputs):
    tables, _ = outputs
    bias = tables["validate/jgb10y_bias"].table
    assert bias["中央値 − 実績(%ポイント)"].tolist() == pytest.approx([0.1, 0.2, 0.3])  # rw とほかの候補を除く
    accuracy = tables["validate/accuracy"].table
    assert accuracy["変数"].iloc[0] == "real_gdp"  # 宣言の順に並べ直す
    convergence = tables["validate/convergence"].table.set_index("項目")  # 項目を縦に並べる
    assert convergence.loc["推定の回数", "選定期間"] == 2 and convergence.loc["推定し直した回数", "選定期間"] == 1


def test_driver_tables(outputs):
    tables, _ = outputs
    n_lags = len(ENDOGENOUS) - 1  # 自分の式では0の、自分のラグの行を除く
    total = 3 + n_lags + 2  # 定数項・自分のラグ・ダミー変数、ほかの変数のラグ、処置変数2つ
    drift = tables["validate/driver_drift"].table.set_index("起点")
    assert drift.loc["2021Q4", "期数"] == 2
    assert drift.loc["2021Q4", "real_gdp 予測"] == pytest.approx(total)
    assert drift.loc["2025Q4", "debt 実績"] == pytest.approx(0.5)
    gdp = tables["validate/drivers_real_gdp"].table.set_index("要因")
    assert list(gdp.columns) == list(DRIVER_ORIGINS)
    assert list(gdp.index[:3]) == ["定数項", "自分のラグ", "ほかの変数のラグ(合計)"]
    assert gdp.loc["ほかの変数のラグ(合計)", "2021Q4"] == pytest.approx(2 * n_lags)  # 2期分
    assert gdp.loc["処置変数：industry_spending", "2025Q4"] == pytest.approx(1.0)
    assert gdp.loc["予測の変化(合計)", "2021Q4"] == pytest.approx(2 * total)
    assert gdp.loc["実績の変化", "2021Q4"] == pytest.approx(1.0)
    lags = tables["validate/drivers_lags"].table
    assert len(lags) == 2 * n_lags and "real_gdp" not in set(lags[lags["変数"] == "real_gdp"]["ラグの変数"])
    coefficients = tables["validate/driver_coefficients"].table.set_index(["式", "係数", "起点"])
    assert len(coefficients) == 2 * len(report.DRIVER_COEFFICIENT_FACTORS) * len(DRIVER_ORIGINS)
    assert list(coefficients.loc[("debt", "外生変数：foreign_gdp", "2025Q4")]) == [0.5, 0.25, 0.75]


def test_sensitivity_tables_put_main_first(outputs):
    tables, _ = outputs
    table = tables["sensitivity/debt_to_gdp"].table
    assert table["場合"].tolist() == ["元の仮定", "官の負担割合の低め", "税収弾性値 1.20", "VARだけで求めた債務残高(付録)"]
    assert "A 中央値" in table and "B-A 中央値" in table  # A・B の水準も並べる
    share = tables["sensitivity/tax_return_share_fy"].table
    assert list(share.columns) == ["場合", "中央値", "5%点", "95%点"]  # シナリオBだけの値
    decomposition = tables["sensitivity/decomposition"].table
    assert set(decomposition["場合"]) == {"元の仮定", "税収弾性値 1.20"}  # 本体と税収弾性値の場合だけ
    addon = tables["sensitivity/addon_annual"]
    assert addon.row_groups == "場合"  # 場合を区分の見出しの行にする
    addon_table = addon.table.set_index("場合")
    assert addon_table.loc["官の負担割合の低め：industry_spending", "2027年度"] == 2.5
    assert tables["sensitivity/debt_to_gdp"].groups["B-A 中央値"] == ("差(B-A)", "中央値")  # 見出しは2段
    assert tables["sensitivity/debt_to_gdp"].widths == {"場合": report.SENSITIVITY_CASE_WIDTH}  # 長い名前を折り返す
    assert not tables["sensitivity/tax_return_share_fy"].groups


def test_figures_hold_expected_panels(outputs):
    _, figures = outputs
    assert len(figures["forecast/scenarios"].panels) == len(report.MAIN_VARIABLES)
    hypothesis = figures["forecast/hypothesis"].panels
    assert [p.title for p in hypothesis] == [
        "債務残高対GDP比", "ネットの利払い費", "ネットの利払い費の名目GDP比", "r − g", "税収として返ってきた割合",
    ]
    differences = figures["forecast/hypothesis_differences"].panels
    assert [p.title for p in differences] == [
        "債務残高対GDP比の差(B − A)", "ネットの利払い費の差(B − A)", "ネットの利払い費の名目GDP比の差(B − A)",
        "r − gの差(B − A)",
    ]
    assert differences[2].unit == "%ポイント" and all(p.zero_line for p in differences)
    assert differences[1].labels[0] == "2027年度"
    sens = figures["sensitivity/differences_1"].panels[0].rows
    assert sens["group"].tolist()[-1] == "付録"
    assert [len(figures[f"sensitivity/differences_{k}"].panels) for k in (1, 2)] == [3, len(report.SENSITIVITY_POINTS) - 3]
    selection = figures["validate/selection"]
    assert len(selection.panels) == len(report.TARGETS)  # 起点1つ × 目的変数3つ
    band = selection.panels[0].bands[0]
    assert band.median.iloc[0] == pytest.approx(ENDOGENOUS["real_gdp"][1])  # 元の単位に戻す


def test_case_names_match_cases():
    settings = sensitivity.Settings(
        shares_low={}, shares_high={}, first_weight=1.5, last_weight=0.5,
        supplementary_ratios=(0.284, 0.898), reference_elasticities=(1.2, 1.0),
    )
    names = sensitivity.case_names(settings)
    assert names[:5] == ["shares_low", "shares_high", "front_loaded", "supplementary_0.284", "supplementary_0.898"]
    assert names[5:9] == ["elasticity_1.2", "elasticity_1", "elasticity_low", "elasticity_high"]
    assert report.case_label("supplementary_0.284", {"changed": {"ratio": 0.284}}) == "補正予算(0.284倍)"
    assert report.case_label("elasticity_low", {"changed": {"e": 1.0942}}) == "税収弾性値 1.09(信頼区間の下端)"


def test_treatment_table_sums_quarters_by_fiscal_year():
    """年度の値は4つの四半期の和で、最初の年度には実績の四半期が入り、B＝A＋上乗せ分になる。"""
    t = report.treatment_table("forecast/treatment_fy", treatment(), levels(), SPECS).table
    years = fiscal_years(FORECAST).unique()
    assert list(t["年度"]) == [f"{y}年度" for y in years]
    raw, lv = treatment(), levels()
    for name in TREATMENT_BASE:
        values = raw.xs(name, level="variable")
        first = values.loc[COMMON, "extension"].sum() + lv.loc[FULL_SAMPLE[-1], name]
        assert t[f"{name} シナリオAの延長分"].iloc[0] == pytest.approx(first)
        assert t[f"{name} 上乗せ分"].iloc[0] == 0.0
        last = values.loc[FORECAST[-4:]]
        assert t[f"{name} シナリオAの延長分"].iloc[-1] == pytest.approx(last["extension"].sum())
        assert t[f"{name} 上乗せ分"].iloc[-1] == pytest.approx(last["addon"].sum())
        a, up, b = (t[f"{name} {c}"] for c in ("シナリオAの延長分", "上乗せ分", "シナリオBの合計"))
        np.testing.assert_allclose(b, a + up)
        np.testing.assert_allclose(t[f"{name} B÷A(倍)"], b / a)


def test_treatment_table_groups_columns_by_variable():
    """LaTeX の見出しは、上の段が変数、下の段が短い名前の2段になる。"""
    table = report.treatment_table("forecast/treatment_fy", treatment(), levels(), SPECS)
    assert set(table.groups) == set(table.table.columns) - {"年度"}
    for name in TREATMENT_BASE:
        assert table.groups[f"{name} シナリオAの延長分"] == (name, "A(延長分)")


def test_treatment_table_stops_when_quarters_are_missing():
    short = treatment().drop(FORECAST[-1], level="quarter")
    with pytest.raises(ValueError, match="予測期間"):
        report.treatment_table("forecast/treatment_fy", short, levels(), SPECS)


def test_run_stops_without_treatment():
    forecast = replace(
        result(0, forecast_meta(), with_paths=True, addon_annual=addon()),
        drivers=scenario_drivers(),
        drivers_meta={"fit_sha256": forecast_meta()["fit_sha256"]},
    )
    with pytest.raises(ValueError, match="treatment"):
        run_report(forecast=forecast)


def test_tax_elasticity_summary_lists_items_vertically():
    """推定期間が1つなので、まとめの表は項目を縦に並べ、行ごとに桁数を決める。"""
    summary = next(t for t in report.tax_elasticity_tables(ELASTICITY) if t.name == "tax_elasticity/summary")
    period = f"{ELASTICITY['first_year']}〜{ELASTICITY['last_year']}年度"
    assert list(summary.table.columns) == ["項目", period]
    items = dict(zip(summary.table["項目"], summary.table[period], strict=True))
    assert items["e(e0 + e1)"] == ELASTICITY["e"]
    assert items["観測数"] == ELASTICITY["nobs"]
    assert len(summary.decimals[period]) == len(summary.table)


def test_forecast_convergence_lists_items_vertically():
    """本番の収束の表は、試した回ごとに列を作り、最後の行に目安を満たしたかを書く。"""
    table = report.forecast_convergence_table("forecast/convergence", forecast_meta())
    assert list(table.table.columns) == ["項目", "1回目"]
    rows = table.table.set_index("項目")["1回目"]
    assert rows["R-hat の最大値"] == pytest.approx(1.004)
    assert rows["目安を満たしたか"] == "はい"
    assert len(table.decimals["1回目"]) == len(table.table)
