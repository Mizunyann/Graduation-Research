"""scenarios 段階(application/scenarios.py)のテスト。シナリオA・Bの入力の書き出しと、税収弾性値の推定とその確かめ、T/Y(Research-Spec.md 5章・7.6節)。"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson

from adapters.models.tax_elasticity import ols
from application import scenarios
from core.accounting import tax_hike_fiscal_years
from core.period import quarters
from core.scenario import Destination
from core.timeline import COMMON, FORECAST, TAX_ELASTICITY_YEARS
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from fakes import FakeDataSource, FakeProjectedPlugin, FakeTreatmentPlugin, FakeVariablePlugin, scenario_sources

YEARS = list(TAX_ELASTICITY_YEARS)
E0, E1 = 0.9, 0.5
HIKE_JUMP = 0.05


def annual(values, first):
    return pd.Series(values, index=pd.period_range(str(first), periods=len(values), freq="Y"))


def make_data(noise=0.0, seed=0):
    """e0・e1 とダミーの効果を決めて作った税収(億円)と名目GDP(10億円)。GDP は1994年度から、税収は1979年度から。"""
    rng = np.random.default_rng(seed)
    gdp_years = range(1994, YEARS[-1] + 1)
    growth_gdp = pd.Series(0.02 + 0.03 * rng.standard_normal(len(gdp_years)), index=gdp_years)
    log_gdp = np.log(500_000) + growth_gdp.cumsum()
    hikes = tax_hike_fiscal_years()
    log_tax = {1995: np.log(500_000)}
    for fy in YEARS:
        jump = HIKE_JUMP * sum(fy in years for years in hikes.values())
        step = 0.01 + E0 * growth_gdp[fy] + E1 * growth_gdp[fy - 1] + jump + noise * rng.standard_normal()
        log_tax[fy] = log_tax[fy - 1] + step
    tax_before = np.full(1995 - 1979, 400_000.0)  # 推定に使わない年度
    tax = annual([*tax_before, *np.exp(pd.Series(log_tax)).to_numpy()], 1979)
    gdp = annual(np.exp(log_gdp).to_numpy(), 1994)
    return tax, gdp


def test_design_uses_30_years_and_tax_hike_dummies():
    tax, gdp = make_data()
    y, x = scenarios.elasticity_design(tax, gdp)
    assert list(y.index) == YEARS and len(y) == 30
    assert list(x.columns) == ["const", "e0", "e1", "tax_hike_1997", "tax_hike_2014", "tax_hike_2019"]
    ones = {name: [fy for fy in YEARS if x.loc[fy, name] == 1] for name in x.columns[3:]}
    assert ones == {"tax_hike_1997": [1997], "tax_hike_2014": [2014], "tax_hike_2019": [2019, 2020]}
    log_gdp = np.log(gdp.to_numpy())
    # 1996年度の e1 は、1995年度の伸び(1994年度から)。自然対数の差で、100倍しない
    assert x.loc[1996, "e1"] == pytest.approx(log_gdp[1] - log_gdp[0])
    assert x.loc[1996, "e0"] == pytest.approx(log_gdp[2] - log_gdp[1])


def test_recovers_elasticities_without_noise():
    tax, gdp = make_data()
    result = scenarios.estimate_tax_elasticity(tax, gdp, ols, 0.95)
    assert (result.e0, result.e1) == (pytest.approx(E0), pytest.approx(E1))
    assert result.e == pytest.approx(E0 + E1)
    for name in ("tax_hike_1997", "tax_hike_2014", "tax_hike_2019"):
        assert result.regression.coefficients.loc[name, "coef"] == pytest.approx(HIKE_JUMP)
    assert (result.first_year, result.last_year) == (1996, 2025)
    assert (result.regression.nobs, result.regression.df_resid) == (30, 24)


def test_interval_of_e_includes_covariance():
    tax, gdp = make_data(noise=0.02, seed=4)
    result = scenarios.estimate_tax_elasticity(tax, gdp, ols, 0.95)
    cov = result.regression.covariance
    se = np.sqrt(cov.loc["e0", "e0"] + cov.loc["e1", "e1"] + 2 * cov.loc["e0", "e1"])
    assert cov.loc["e0", "e1"] != 0
    assert result.se_e == pytest.approx(se)
    half = stats.t.ppf(0.975, 24) * se
    assert (result.e_low, result.e_high) == (pytest.approx(result.e - half), pytest.approx(result.e + half))
    narrower = scenarios.estimate_tax_elasticity(tax, gdp, ols, 0.9)
    assert narrower.e_high - narrower.e_low < result.e_high - result.e_low


def test_tax_to_gdp_converts_units():
    """T/Y は2025年度の税収(億円)÷名目GDP(10億円)を、どちらも兆円にしてから割る。"""
    tax, gdp = make_data()
    result = scenarios.estimate_tax_elasticity(tax, gdp, ols, 0.95)
    assert result.tax_to_gdp_year == 2025
    assert result.tax_to_gdp == pytest.approx((tax.iloc[-1] / 1e4) / (gdp.iloc[-1] / 1e3))


def test_stops_when_years_are_missing_or_not_positive():
    tax, gdp = make_data()
    with pytest.raises(ValueError, match="名目GDP.*1994"):
        scenarios.estimate_tax_elasticity(tax, gdp.iloc[1:], ols, 0.95)
    with pytest.raises(ValueError, match="一般会計税収.*2025"):
        scenarios.estimate_tax_elasticity(tax.iloc[:-1], gdp, ols, 0.95)
    with pytest.raises(ValueError, match="正でない"):
        scenarios.estimate_tax_elasticity(tax.where(tax.index.year != 2000, 0.0), gdp, ols, 0.95)
    with pytest.raises(ValueError, match="信頼区間"):
        scenarios.estimate_tax_elasticity(tax, gdp, ols, 1.0)


def _spec(name, role):
    return VariableSpec(name=name, label=name, role=role, form=Form.LOG100, seasonal=Seasonal.NONE, unit="兆円")


def _run_inputs(noise=0.02, seed=4):
    """run に渡すプラグイン・過去の値・取得先と、書かれたものを受け取る Outputs。"""
    index = quarters("2025Q1", "2026Q2")
    levels = pd.DataFrame(
        {name: np.linspace(1.0, 2.0, len(index)) for name in ("gdp", "oil", "spend", "invest")}, index=index
    )
    plugins = [
        FakeVariablePlugin(_spec("gdp", Role.ENDOGENOUS), levels["gdp"]),
        FakeProjectedPlugin(_spec("oil", Role.EXOGENOUS), levels["oil"]),
        FakeTreatmentPlugin(_spec("spend", Role.TREATMENT), levels["spend"]),
        FakeTreatmentPlugin(
            _spec("invest", Role.TREATMENT), levels["invest"], destination=Destination.PUBLIC_INVESTMENT
        ),
    ]
    tax, gdp = make_data(noise=noise, seed=seed)
    sources = {
        **scenario_sources(),
        "mof_tax": FakeDataSource("mof_tax", {"zeisyu": tax.to_frame("一般会計税収")}),
        "esri_qe": FakeDataSource("esri_qe", {"gaku-mfy": gdp.to_frame("GDP")}),
    }
    written = {}
    outputs = scenarios.Outputs(
        write_exogenous=lambda t: written.__setitem__("exogenous", t),
        write_treatment=lambda t: written.__setitem__("treatment", t),
        write_addon_annual=lambda t: written.__setitem__("addon_annual", t),
        write_elasticity=lambda r: written.__setitem__("elasticity", r),
    )
    return plugins, levels, sources, outputs, written


def test_run_writes_scenario_inputs():
    plugins, levels, sources, outputs, written = _run_inputs()
    scenarios.run(plugins, levels, sources, ols, 0.95, outputs)
    exogenous = written["exogenous"]
    assert list(exogenous.columns) == ["oil"] and exogenous.index.equals(FORECAST)
    assert (exogenous["oil"] == levels["oil"].iloc[-1]).all()
    treatment = written["treatment"]
    assert list(treatment.columns) == ["extension", "addon"]
    assert treatment.index.names == ["quarter", "variable"]
    assert list(treatment.index[:2]) == [(FORECAST[0], "spend"), (FORECAST[0], "invest")]
    assert len(treatment) == 2 * len(FORECAST)
    # 2026年度の残りは上乗せ分が0で、延長分は過去の最後の値のまま
    common = treatment.loc[list(COMMON)]
    assert (common["addon"] == 0).all() and (common["extension"] == 2.0).all()
    assert list(written["addon_annual"].columns) == ["spend", "invest"]
    assert treatment.loc[(pd.Period("2027Q2"), "invest"), "addon"] == pytest.approx(
        written["addon_annual"].loc[2027, "invest"] / 4
    )


def test_run_rejects_plugins_of_wrong_kind():
    plugins, levels, sources, outputs, _ = _run_inputs()
    not_projected = FakeVariablePlugin(_spec("oil", Role.EXOGENOUS), levels["oil"])
    with pytest.raises(TypeError, match="ProjectedVariablePlugin"):
        scenarios.run([not_projected, *plugins[2:]], levels, sources, ols, 0.95, outputs)
    not_treatment = FakeProjectedPlugin(_spec("spend", Role.TREATMENT), levels["spend"])
    with pytest.raises(TypeError, match="TreatmentVariablePlugin"):
        scenarios.run([plugins[1], not_treatment, plugins[3]], levels, sources, ols, 0.95, outputs)


def test_run_writes_record():
    plugins, levels, sources, outputs, written = _run_inputs()
    tax, gdp = make_data(noise=0.02, seed=4)
    result = scenarios.run(plugins, levels, sources, ols, 0.95, outputs)
    # 取得先の表から読んだ税収と名目GDPで推定している
    expected = scenarios.estimate_tax_elasticity(tax, gdp, ols, 0.95)
    assert (result.e0, result.e1, result.tax_to_gdp) == (expected.e0, expected.e1, expected.tax_to_gdp)
    record = written["elasticity"]
    assert record["e0"] == result.e0 and record["e_low"] == result.e_low
    assert record["nobs"] == 30 and record["df_resid"] == 24
    assert record["tax_to_gdp"] == result.tax_to_gdp and record["interval"] == 0.95
    assert list(record["coefficients"]) == list(result.regression.coefficients.index)
    assert set(record["coefficients"]["e0"]) == {"coef", "se", "t", "p"}
    checks = record["checks"]
    assert set(checks) == {
        "test_e", "corr_e0_e1", "leave_one_out", "excluded", "autocorrelation", "without_e1", "halves"
    }
    assert list(checks["leave_one_out"]) == [str(fy) for fy in YEARS]
    assert [item["years"] for item in checks["excluded"]] == [[2008, 2009], [2020, 2021], [2008, 2009, 2020, 2021]]
    assert [(h["first_year"], h["last_year"]) for h in checks["halves"]] == [(1996, 2010), (2011, 2025)]
    assert [b["lags"] for b in checks["autocorrelation"]["breusch_godfrey"]] == [1, 2]
    assert set(checks["without_e1"]) == {"nobs", "df_resid", "e0"}


def test_checks_match_statsmodels():
    """e の検定・推定値どうしの相関・Durbin–Watson・Breusch–Godfrey が statsmodels の結果と一致する。"""
    tax, gdp = make_data(noise=0.02, seed=4)
    checks = scenarios.check_tax_elasticity(tax, gdp, ols)
    y, x = scenarios.elasticity_design(tax, gdp)
    fit = sm.OLS(y, x).fit()
    for name, value in (("zero", 0), ("one", 1)):
        test = fit.t_test(f"e0 + e1 = {value}")
        assert checks.tests_e[name] == (pytest.approx(test.tvalue.item()), pytest.approx(test.pvalue.item()))
    cov = fit.cov_params()
    assert checks.corr_e0_e1 == pytest.approx(cov.loc["e0", "e1"] / np.sqrt(cov.loc["e0", "e0"] * cov.loc["e1", "e1"]))
    assert checks.durbin_watson == pytest.approx(durbin_watson(fit.resid))
    for lags in (1, 2):
        lm, p = acorr_breusch_godfrey(fit, lags, result_object=True)[:2]
        assert checks.breusch_godfrey[lags] == (pytest.approx(lm), pytest.approx(p))


def test_checks_refit_without_zero_dummies():
    """推定し直すときは、除いた年度の分だけ観測数が減り、0だけになった引き上げダミーは除く。"""
    tax, gdp = make_data(noise=0.02, seed=4)
    checks = scenarios.check_tax_elasticity(tax, gdp, ols)
    y, x = scenarios.elasticity_design(tax, gdp)
    dropped_2000 = checks.leave_one_out[2000]
    assert (dropped_2000.nobs, dropped_2000.df_resid) == (29, 23)
    assert dropped_2000.coefficients.loc["e1", "coef"] == pytest.approx(
        sm.OLS(y.drop(2000), x.drop(2000)).fit().params["e1"]
    )
    for fy, dummy in ((1997, "tax_hike_1997"), (2014, "tax_hike_2014")):
        refit = checks.leave_one_out[fy]
        assert dummy not in refit.coefficients.index
        assert (refit.nobs, refit.df_resid) == (29, 24)
    # 2019年度のダミーは2020年度にも1を置くため、2020・2021年度を除いても残る
    covid = dict(checks.excluded)[(2020, 2021)]
    assert "tax_hike_2019" in covid.coefficients.index and covid.nobs == 28
    assert dict(checks.excluded)[(2008, 2009, 2020, 2021)].nobs == 26
    assert "e1" not in checks.without_e1.coefficients.index and checks.without_e1.df_resid == 25
    first, second = (refit for _, refit in checks.halves)
    # 前半は1997年度のダミー、後半は2014・2019年度のダミーだけが残る
    assert list(first.coefficients.index) == ["const", "e0", "e1", "tax_hike_1997"]
    assert list(second.coefficients.index) == ["const", "e0", "e1", "tax_hike_2014", "tax_hike_2019"]
    assert (first.nobs, second.nobs) == (15, 15)
