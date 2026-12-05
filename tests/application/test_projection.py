"""application/projection.py のテスト(Research-Spec.md 6.5節・7.5節・7.6節)。"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from adapters.transforms.model_form import dummy_series, log100
from application import projection as pj
from application.ports import FittedModel
from core import accounting as ac
from core.dummies import DUMMIES
from core.period import quarters
from core.timeline import FORECAST
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from fakes import FakeDataSource


def _levels(end="2026Q2"):
    index = quarters("2025Q3", end)
    n = len(index)
    return pd.DataFrame(
        {
            "debt": np.linspace(1300.0, 1340.0, n),
            "boj_share": np.full(n, 40.0),
            "jgb10y": np.linspace(1.5, 2.5, n),
            "neer": np.full(n, 70.0),
        },
        index=index,
    )


def _monthly(values: dict) -> pd.DataFrame:
    """2026年1〜6月の月次の表。values は 列 → {月: 値}。書いていない月は欠損値。"""
    months = pd.period_range("2026-01", "2026-06", freq="M")
    return pd.DataFrame({k: [v.get(str(m), np.nan) for m in months] for k, v in values.items()}, index=months)


def _sources():
    years = pd.period_range("2024", "2026", freq="Y")
    return {
        "mof_avg_rate": FakeDataSource("mof_avg_rate", {"rate": pd.DataFrame({"rate": [0.8, 0.9]}, index=years[:2].year)}),
        "mof_issuance": FakeDataSource(
            "mof_issuance", {"refunding": pd.DataFrame({"借換債": [1.0e6, 1.2e6, 1.3e6]}, index=years)}
        ),
        "mof_jgb_by_rate": FakeDataSource(
            "mof_jgb_by_rate",
            {"outstanding": pd.DataFrame({"合計": [1.1e7], "無利子": [4.0e5]}, index=pd.PeriodIndex(["2025"], freq="Y"))},
        ),
        "boj": FakeDataSource(
            "boj",
            {
                "PF02": _monthly(
                    {
                        "PFGD@01": {"2026-03": 1.4e6, "2026-06": 1.5e6},
                        "PFGD@04": {"2026-06": 1.0e5},
                        "PFGD220": {"2026-02": 1.0e6, "2026-03": 5.0e6, "2026-06": 4.9e6},
                    }
                ),
                "BS01": _monthly(
                    {"MABJML11": {"2026-06": 4.4e6}, "MABJML1": {"2026-02": 1.2e6, "2026-03": 1.2e6, "2026-06": 1.15e6}}
                ),
                "FM08": _monthly({"FXERM08": {"2026-06": 160.0}}),
            },
        ),
        "mof_filp": FakeDataSource(
            "mof_filp", {"zaiyuu0806": pd.DataFrame({"金額": [1.2e6]}, index=pd.Index(["貸付金"], name="種別"))}
        ),
        "mof_fx_reserves": FakeDataSource(
            "mof_fx_reserves", {"reserves0806": pd.DataFrame({"金額": [1.1e6]}, index=pd.Index(["１．外貨"], name="項目"))}
        ),
        "mof_fx_fund": FakeDataSource(
            "mof_fx_fund", {"gaitametokkai": pd.DataFrame({"令和7年度": [0.025]}, index=pd.Index(["運用資産利回り"]))}
        ),
    }


def test_interest_base_from_levels_and_sources():
    levels = _levels()
    base = pj.interest_base(levels, _sources())
    # φ = (2026年度の借換債 − 2025年度末の割引国債) ÷ (2025年度末の普通国債 − 割引国債)
    phi = (1.3e6 - 4.0e5) / (1.1e7 - 4.0e5)
    assert base.refinancing_share == pytest.approx(phi)
    # r̄：2025年度末の0.9%から、季節調整済みの D(levels)と国庫短期証券の全体(3月末・6月末)で1期進める
    expected = ac.update_average_rate(
        0.9, levels["debt"].iloc[-2], levels["debt"].iloc[-1], levels["jgb10y"].iloc[-1], phi, 140.0, 150.0
    )
    assert base.average_rate == pytest.approx(expected)
    # ①a・①b の S は日銀の保有分を除いた額(兆円)
    assert base.bills == pytest.approx(150.0 - 10.0)
    # k = 当座預金 ÷ (日銀保有割合 × D)。D と保有割合は levels の起点の値
    assert base.current_account_ratio == pytest.approx(440.0 / (0.4 * 1340.0))
    assert base.fiscal_loans == pytest.approx(120.0)
    assert base.fx_reserves == pytest.approx(1.1e6 * 160.0 * 1e-6)
    assert base.exchange_rate == 70.0
    assert base.fx_yield == pytest.approx(2.5)
    # 日銀保有割合の下限の m × N：m は四半期末(3月・6月)の「日銀の保有額 ÷ 日銀券」の最小値(2月は数えない)、
    # N は起点の日銀券(兆円)
    m = min(5.0e6 / 1.2e6, 4.9e6 / 1.15e6)
    assert base.holdings_floor == pytest.approx(m * 115.0)


def test_interest_base_stops_on_wrong_origin_or_missing_values():
    with pytest.raises(ValueError, match="起点"):
        pj.interest_base(_levels(end="2026Q1"), _sources())
    sources = _sources()
    sources["mof_avg_rate"] = FakeDataSource("mof_avg_rate", {"rate": pd.DataFrame({"rate": [0.8]}, index=[2024])})
    with pytest.raises(ValueError, match="平均利率.*2025年度"):
        pj.interest_base(_levels(), sources)
    sources = _sources()
    sources["boj"] = FakeDataSource(
        "boj",
        {
            "PF02": _monthly({"PFGD@01": {"2026-06": 1.5e6}, "PFGD@04": {"2026-06": 0.0}, "PFGD220": {"2026-06": 4.9e6}}),
            "BS01": _monthly({"MABJML11": {"2026-06": 4.4e6}, "MABJML1": {"2026-06": 1.15e6}}),
            "FM08": _monthly({"FXERM08": {"2026-06": 160.0}}),
        },
    )
    with pytest.raises(ValueError, match="国庫短期証券.*2026-03"):
        pj.interest_base(_levels(), sources)


# ---------------------------------------------------------------------------
# 予測と事後計算
# ---------------------------------------------------------------------------

ENDOGENOUS = {
    "real_gdp": Form.LOG100,
    "jgb10y": Form.LEVEL,
    "debt": Form.LOG100,
    "boj_share": Form.LEVEL,
    "policy_rate": Form.LEVEL,
    "gdp_deflator": Form.LOG100,
    "neer": Form.LEVEL,
}
N_DRAWS = 6
BASE = ac.InterestBase(
    average_rate=1.0,
    refinancing_share=0.09,
    current_account_ratio=0.9,
    bills=130.0,
    fiscal_loans=120.0,
    fx_reserves=180.0,
    exchange_rate=70.0,
    fx_yield=2.5,
    holdings_floor=80.0,
)
ELASTICITY = pj.Elasticity(e0=2.0, e1=-0.25, tax_to_gdp=0.125)


def _spec(name, role, form):
    return VariableSpec(name=name, label=name, role=role, form=form, seasonal=Seasonal.NONE, unit="兆円")


SPECS = [
    *(_spec(name, Role.ENDOGENOUS, form) for name, form in ENDOGENOUS.items()),
    _spec("oil", Role.EXOGENOUS, Form.LOG100),
    _spec("spend", Role.TREATMENT, Form.LOG100),
    _spec("invest", Role.TREATMENT, Form.LOG100),
]
FORMS = {s.name: s.form for s in SPECS}


def _history():
    index = quarters("2025Q3", "2026Q2")
    return pd.DataFrame(
        {
            "real_gdp": [140.0, 141.0, 142.0, 143.0],
            "jgb10y": [1.5, 1.8, 2.2, 2.5],
            "debt": [1320.0, 1330.0, 1340.0, 1345.0],
            "boj_share": [40.0, 39.0, 38.0, 37.0],
            "policy_rate": [0.5, 0.5, 0.75, 0.75],
            "gdp_deflator": [110.0, 111.0, 112.0, 113.0],
            "neer": [70.0, 69.0, 69.0, 68.0],
        },
        index=index,
    )


class _LagFit(FittedModel):
    """前の期の値から1期ずつ進め、1期ごとの処理を呼ぶ偽物の推定結果(値はモデルに入れる形)。

    - 実質GDP：前の期 + 0.5 + 0.1 ×(そのシナリオと A の産業向け支出の差、自然対数の100倍)+ 組ごとの違い
    - デフレーター：前の期 + 0.2、債務残高：前の期 + 0.5
    - 10年物国債の金利：前の期 + 0.01 ×(前の期の債務残高 − 起点の債務残高)(置き換えた債務が跳ね返るのを見る)
    - そのほか：前の期のまま
    """

    def __init__(self, last: pd.Series):
        self.last = last
        self.received = None

    def simulate(self, futures, step_hook=None):
        self.received = futures
        names = list(self.last.index)
        col = {n: i for i, n in enumerate(names)}
        horizon = len(next(iter(futures.values())))
        paths = {s: np.empty((N_DRAWS, horizon, len(names))) for s in futures}
        start = np.broadcast_to(self.last.to_numpy(), (N_DRAWS, len(names)))
        for step in range(horizon):
            for s, path in paths.items():
                prev = start if step == 0 else path[:, step - 1, :]
                new = prev.copy()
                push = futures[s]["spend"].iloc[step] - futures["A"]["spend"].iloc[step]
                new[:, col["real_gdp"]] += 0.5 + 0.1 * push + 0.01 * np.arange(N_DRAWS)
                new[:, col["gdp_deflator"]] += 0.2
                new[:, col["debt"]] += 0.5
                new[:, col["jgb10y"]] += 0.01 * (prev[:, col["debt"]] - self.last["debt"])
                path[:, step, :] = new
            if step_hook is not None:
                step_hook(step, paths)
        coords = {"draw": np.arange(N_DRAWS), "period": [str(q) for q in FORECAST], "variable": names}
        return {s: xr.DataArray(p, coords=coords, dims=("draw", "period", "variable")) for s, p in paths.items()}

    def diagnostics(self):
        return None

    def to_dataset(self):
        raise NotImplementedError


def _model_last(history):
    last = history.iloc[-1]
    return pd.Series({n: 100 * np.log(last[n]) if FORMS[n] is Form.LOG100 else last[n] for n in ENDOGENOUS})


def _inputs(addon=1.0):
    exogenous = pd.DataFrame({"oil": 80.0}, index=FORECAST)
    common = FORECAST < pd.Period("2027Q2", freq="Q")
    a = pd.DataFrame({"spend": 1.0, "invest": 7.0}, index=FORECAST)
    b = a.copy()
    b.loc[~common, "spend"] += addon
    b.loc[~common, "invest"] += addon / 2
    return pj.ProjectionInputs(exogenous=exogenous, treatments={"A": a, "B": b})


def _project(addon=1.0, elasticity=ELASTICITY):
    history = _history()
    fit = _LagFit(_model_last(history))
    ds = pj.project(fit, SPECS, history, _inputs(addon), BASE, elasticity, log100, dummy_series)
    return ds, fit, history


def _lv(ds, scenario, variable):
    return ds["level"].sel(scenario=scenario, variable=variable).to_numpy()


def test_futures_are_in_model_form_with_zero_dummies():
    table = pj.futures(SPECS, _inputs(), log100, dummy_series)
    assert set(table) == {"A", "B"}
    b = table["B"]
    assert list(b.index) == list(FORECAST)
    assert b["oil"].iloc[0] == pytest.approx(100 * np.log(80.0))
    assert b.loc["2027Q2", "spend"] == pytest.approx(100 * np.log(2.0))
    for dummy in DUMMIES:
        assert (b[dummy.spec.name] == 0).all()


def test_scenario_treatments_from_treatment_table():
    index = pd.MultiIndex.from_product([FORECAST[:2], ["spend", "invest"]], names=["quarter", "variable"])
    table = pd.DataFrame({"extension": [1.0, 7.0, 1.0, 7.0], "addon": [0.0, 0.0, 2.0, 1.0]}, index=index)
    out = pj.scenario_treatments(table)
    assert list(out["A"].columns) == ["spend", "invest"]
    assert out["A"].iloc[1].tolist() == [1.0, 7.0]
    assert out["B"].iloc[1].tolist() == [3.0, 8.0]


def test_same_treatments_give_same_paths_and_no_gap():
    ds, _, _ = _project(addon=0.0)
    np.testing.assert_allclose(_lv(ds, "B", "debt"), _lv(ds, "A", "debt"))
    assert np.allclose(ds["gap"], 0) and np.allclose(ds["gap_tax"], 0)
    np.testing.assert_allclose(ds["interest_total"].sel(scenario="B"), ds["interest_total"].sel(scenario="A"))


def test_first_step_by_hand():
    ds, _, history = _project()
    origin = history.iloc[-1]
    step = 0
    nominal = {s: _lv(ds, s, "real_gdp")[:, step] * _lv(ds, s, "gdp_deflator")[:, step] / 100 for s in ("A", "B")}
    np.testing.assert_allclose(ds["nominal_gdp"].sel(scenario="A")[:, step], nominal["A"])
    # 利払い費は起点(2026Q2)の levels の残高・保有割合・為替と、出発点の平均利率から
    cost = ac.net_interest(origin["debt"], origin["boj_share"], BASE.average_rate,
                           _lv(ds, "A", "policy_rate")[:, step], origin["neer"], BASE)
    np.testing.assert_allclose(ds["interest_total"].sel(scenario="A")[:, step], cost.total)
    np.testing.assert_allclose(ds["interest_bills"].sel(scenario="A")[:, step], BASE.bills * 0.75 / 400)
    # 平均利率：起点の D から1期進める(国庫短期証券は S で固定)
    rate = ac.update_average_rate(BASE.average_rate, origin["debt"], _lv(ds, "A", "debt")[:, step],
                                  _lv(ds, "A", "jgb10y")[:, step], BASE.refinancing_share, BASE.bills, BASE.bills)
    np.testing.assert_allclose(ds["average_rate"].sel(scenario="A")[:, step], rate)
    # 2026Q3 は共通の期間で、上乗せ分がないため Δ^会計 は0
    assert np.allclose(ds["gap"][:, step], 0)


def test_budget_constraint_replaces_debt_b_and_feeds_back():
    ds, _, _ = _project()
    periods = list(ds["period"].to_numpy())
    t = periods.index("2027Q2")
    spending = 1.0 + 0.5  # 上乗せ分(兆円)の2つの処置変数の合計
    nominal = ds["nominal_gdp"]
    gdp_diff = (nominal.sel(scenario="B") - nominal.sel(scenario="A")).to_numpy()
    interest = ds["interest_total"]
    interest_diff = (interest.sel(scenario="B") - interest.sel(scenario="A")).to_numpy()
    # 2027Q2 の更新：前の期まで Δ^会計 は0、4期前の名目GDPの差は0
    expected = spending - 0.125 * 2.0 * gdp_diff[:, t] + interest_diff[:, t]
    np.testing.assert_allclose(ds["gap"][:, t], expected)
    np.testing.assert_allclose(_lv(ds, "B", "debt")[:, t], _lv(ds, "A", "debt")[:, t] + expected)
    # 4期後(2028Q2)には、4期前の名目GDPの差に e1 が掛かる
    t4 = periods.index("2028Q2")
    step = ac.accounting_gap(ds["gap"][:, t4 - 1].to_numpy(), spending, gdp_diff[:, t4], gdp_diff[:, t],
                             interest_diff[:, t4], 0.125, 2.0, -0.25)
    np.testing.assert_allclose(ds["gap"][:, t4], step.gap)
    # 内訳の累計を足し引きすると Δ^会計 になる
    np.testing.assert_allclose(ds["gap"], ds["gap_spending"] - ds["gap_tax"] + ds["gap_interest"])
    assert ds["gap_spending"][0, -1] == pytest.approx(spending * len(periods[t:]))
    # 置き換えた債務残高が、次の期の10年物国債の金利に跳ね返る(偽物のモデルの係数 0.01)
    jgb_diff = _lv(ds, "B", "jgb10y")[:, t + 1] - _lv(ds, "A", "jgb10y")[:, t + 1]
    debt_diff = 100 * np.log(_lv(ds, "B", "debt")[:, t]) - 100 * np.log(_lv(ds, "A", "debt")[:, t])
    np.testing.assert_allclose(jgb_diff - (_lv(ds, "B", "jgb10y")[:, t] - _lv(ds, "A", "jgb10y")[:, t]), 0.01 * debt_diff)


def test_post_calculations():
    ds, _, history = _project()
    nominal_hist = (history["real_gdp"] * history["gdp_deflator"] / 100).to_numpy()
    nominal = ds["nominal_gdp"].sel(scenario="A").to_numpy()
    # 債務残高対GDP比の最初の期は、起点までの3期の実績と予測の1期目の名目GDPの合計で割る
    first = _lv(ds, "A", "debt")[:, 0] / (nominal_hist[-3:].sum() + nominal[:, 0]) * 100
    np.testing.assert_allclose(ds["debt_to_gdp"].sel(scenario="A")[:, 0], first)
    assert list(ds["fiscal_year"].to_numpy()) == [2027, 2028, 2029, 2030, 2031]
    periods = list(ds["period"].to_numpy())
    fy2027 = [periods.index(q) for q in ("2027Q2", "2027Q3", "2027Q4", "2028Q1")]
    total = ds["interest_total"].sel(scenario="A").to_numpy()
    np.testing.assert_allclose(ds["interest_fy"].sel(scenario="A", fiscal_year=2027), total[:, fy2027].sum(axis=1))
    # 2026年度の名目GDPは、起点(実績)と予測の3期の合計。2027年度の伸び率はそれとの比
    fy2026 = nominal_hist[-1] + nominal[:, :3].sum(axis=1)
    growth = (nominal[:, fy2027].sum(axis=1) / fy2026 - 1) * 100
    np.testing.assert_allclose(ds["nominal_growth_fy"].sel(scenario="A", fiscal_year=2027), growth)
    r = ds["effective_rate_fy"].sel(scenario="A", fiscal_year=2027)
    np.testing.assert_allclose(ds["rate_minus_growth_fy"].sel(scenario="A", fiscal_year=2027), r - growth)
    # 年度末(翌年のQ1)の累計と、税収として返ってきた割合
    end = periods.index("2028Q1")
    np.testing.assert_allclose(ds["gap_tax_fy"].sel(fiscal_year=2027), ds["gap_tax"][:, end])
    np.testing.assert_allclose(
        ds["tax_return_share_fy"].sel(fiscal_year=2027), ds["gap_tax"][:, end] / ds["gap_spending"][:, end] * 100
    )


def test_summarize_rows():
    ds, _, _ = _project()
    table = pj.summarize(ds, FORMS)
    assert list(table.columns) == list(pj.SUMMARY_COLUMNS)
    debt = table[table["indicator"] == "debt"]
    assert set(debt["scenario"]) == {"A", "B", "B-A"} and len(debt) == 3 * len(FORECAST)
    # 正である確率は差の行だけ
    assert table.loc[table["scenario"] != "B-A", "p_positive"].isna().all()
    assert table.loc[table["scenario"] == "B-A", "p_positive"].notna().all()
    # 「何%違うか」は自然対数の100倍の変数だけ、差の行だけ
    pct = table[table["indicator"].str.endswith("_pct")]
    assert set(pct["indicator"]) == {"real_gdp_pct", "debt_pct", "gdp_deflator_pct"}
    assert set(pct["scenario"]) == {"B-A"}
    # Δ^会計 とその内訳、税収として返ってきた割合はシナリオBだけ
    assert set(table.loc[table["indicator"].str.startswith("gap"), "scenario"]) == {"B"}
    share = table[table["indicator"] == "tax_return_share_fy"]
    assert list(share["period"]) == ["2027", "2028", "2029", "2030", "2031"]
    row = table[(table["indicator"] == "debt") & (table["scenario"] == "B-A")].iloc[-1]
    diff = _lv(ds, "B", "debt")[:, -1] - _lv(ds, "A", "debt")[:, -1]
    assert row["q50"] == pytest.approx(np.quantile(diff, 0.5)) and row["mean"] == pytest.approx(diff.mean())


def test_bounds_shares():
    ds, _, history = _project()
    at_bound = ds["boj_share_at_bound"].copy()
    at_bound.loc[{"scenario": "B", "period": "2026Q3"}] = [True, False, False, False, True, False]
    level = ds["level"].copy()
    level.loc[{"scenario": "A", "variable": "policy_rate", "period": "2026Q4"}] = [0.1, 0.6, 0.6, 0.6, 0.6, 0.6]
    table = pj.bounds(ds.assign(level=level, boj_share_at_bound=at_bound), history)
    assert list(table.columns) == list(pj.BOUNDS_COLUMNS)
    row = table[(table["scenario"] == "B") & (table["period"] == "2026Q3")].iloc[0]
    assert row["boj_share_at_bound"] == pytest.approx(2 / 6)
    # 推定期間の最小値は0.5。0.1 の1組だけが下回る
    row = table[(table["scenario"] == "A") & (table["period"] == "2026Q4")].iloc[0]
    assert row["policy_rate_below_min"] == pytest.approx(1 / 6)


def test_project_stops_on_wrong_origin():
    history = _history().iloc[:-1]
    with pytest.raises(ValueError, match="起点"):
        pj.project(_LagFit(_model_last(_history())), SPECS, history, _inputs(), BASE, ELASTICITY, log100, dummy_series)


class _FallingShareFit(_LagFit):
    """日銀保有割合が前の期から10ポイントずつ下がり、4期目に下限(約6%)を下回る偽物。

    前の期の値(切り詰めた後の値)から下げるため、VARの中で切り詰めた値が次の期のラグになることを確かめられる。
    """

    def simulate(self, futures, step_hook=None):
        col = list(self.last.index).index("boj_share")

        def hook(step, paths):
            for path in paths.values():
                prev = self.last["boj_share"] if step == 0 else path[:, step - 1, col]
                path[:, step, col] = prev - 10.0
            if step_hook is not None:
                step_hook(step, paths)

        return super().simulate(futures, hook)


def _falling(options=pj.ProjectionOptions()):
    history = _history()
    fit = _FallingShareFit(_model_last(history))
    return pj.project(fit, SPECS, history, _inputs(), BASE, ELASTICITY, log100, dummy_series, options), history


def _floor(ds, scenario, t):
    """t 期末の下限(%)= 100 × m × N ÷ その期の債務残高(Bは置き換えた後の値)。"""
    return 100 * BASE.holdings_floor / _lv(ds, scenario, "debt")[:, t]


def test_boj_share_is_clipped_inside_var():
    ds, history = _falling()
    share = _lv(ds, "A", "boj_share")
    np.testing.assert_allclose(share[:, :3], np.broadcast_to([27.0, 17.0, 7.0], (N_DRAWS, 3)))
    # 4期目は 7 − 10 = −3 が下限に収まる。B の下限は置き換えた後の D^B で決まる
    for s in ("A", "B"):
        np.testing.assert_allclose(_lv(ds, s, "boj_share")[:, 3], _floor(ds, s, 3))
    # 収めた値が次の期のラグになる(下限 − 10 がまた下限に収まる)
    np.testing.assert_allclose(share[:, 4], _floor(ds, "A", 4))
    # 5期目の利払い費は、期首(4期目末)の収めた保有割合で計算する
    t = 4
    debt_prev, neer_prev = _lv(ds, "A", "debt")[:, t - 1], _lv(ds, "A", "neer")[:, t - 1]
    rate_prev = ds["average_rate"].sel(scenario="A")[:, t - 1].to_numpy()
    cost = ac.net_interest(debt_prev, share[:, t - 1], rate_prev, _lv(ds, "A", "policy_rate")[:, t], neer_prev, BASE)
    np.testing.assert_allclose(ds["interest_bonds"].sel(scenario="A")[:, t], cost.bonds)
    np.testing.assert_allclose(ds["interest_reserves"].sel(scenario="A")[:, t], cost.reserves)
    # 下限に当たった組の割合は、収める前の値で数える。3期目(7%)までは当たらず、4期目から当たる
    table = pj.bounds(ds, history)
    a = table[table["scenario"] == "A"].set_index("period")["boj_share_at_bound"]
    assert (a.iloc[:3] == 0).all() and (a.iloc[3:] == 1).all()


def test_boj_share_without_clipping_in_var_is_clipped_only_inside_interest():
    ds, history = _falling(pj.ProjectionOptions(clip_in_var=False))
    share = _lv(ds, "A", "boj_share")
    assert share[0, 3] == pytest.approx(-3.0)  # VARの経路は切り詰めない(37 − 40)
    t = 4
    debt_prev, neer_prev = _lv(ds, "A", "debt")[:, t - 1], _lv(ds, "A", "neer")[:, t - 1]
    rate_prev = ds["average_rate"].sel(scenario="A")[:, t - 1].to_numpy()
    floor = _floor(ds, "A", t - 1)
    cost = ac.net_interest(debt_prev, floor, rate_prev, _lv(ds, "A", "policy_rate")[:, t], neer_prev, BASE)
    np.testing.assert_allclose(ds["interest_bonds"].sel(scenario="A")[:, t], cost.bonds)
    np.testing.assert_allclose(
        ds["net_liabilities_prev"].sel(scenario="A")[:, t], ac.net_liabilities(debt_prev, floor, neer_prev, BASE)
    )
    table = pj.bounds(ds, history)
    assert table.loc[(table["scenario"] == "A") & (table["period"] == "2027Q2"), "boj_share_at_bound"].iloc[0] == 1.0


def test_same_holdings_as_a_replaces_b_share_only_inside_interest():
    base, _ = _falling()
    ds, _ = _falling(pj.ProjectionOptions(same_holdings_as_a=True))
    # VARの経路は本体と同じ
    np.testing.assert_allclose(_lv(ds, "B", "boj_share"), _lv(base, "B", "boj_share"))
    np.testing.assert_allclose(ds["interest_total"].sel(scenario="A"), base["interest_total"].sel(scenario="A"))
    # B の利払い費は「A の保有額 ÷ B の債務残高」で計算する(上乗せ分のある 2027Q2 の次の期)
    t = list(ds["period"].to_numpy()).index("2027Q3")
    debt_a, debt_b = _lv(ds, "A", "debt")[:, t - 1], _lv(ds, "B", "debt")[:, t - 1]
    assert (debt_b != debt_a).all()
    share = ac.clip_boj_share(_lv(ds, "A", "boj_share")[:, t - 1] * debt_a / debt_b, debt_b, BASE.holdings_floor)
    rate_prev = ds["average_rate"].sel(scenario="B")[:, t - 1].to_numpy()
    cost = ac.net_interest(debt_b, share, rate_prev, _lv(ds, "B", "policy_rate")[:, t], _lv(ds, "B", "neer")[:, t - 1],
                           BASE)
    np.testing.assert_allclose(ds["interest_total"].sel(scenario="B")[:, t], cost.total)


def test_without_replacing_debt_b_keeps_var_debt_and_records_gap():
    history = _history()
    base = pj.project(_LagFit(_model_last(history)), SPECS, history, _inputs(), BASE, ELASTICITY, log100, dummy_series)
    ds = pj.project(
        _LagFit(_model_last(history)), SPECS, history, _inputs(), BASE, ELASTICITY, log100, dummy_series,
        pj.ProjectionOptions(replace_debt_b=False),
    )
    # B の債務残高は VAR の経路のまま(偽物のモデルでは A と同じ)。置き換えた債務の跳ね返りもない
    np.testing.assert_allclose(_lv(ds, "B", "debt"), _lv(ds, "A", "debt"))
    np.testing.assert_allclose(_lv(ds, "B", "jgb10y"), _lv(ds, "A", "jgb10y"))
    assert not np.allclose(_lv(base, "B", "debt"), _lv(base, "A", "debt"))
    # Δ^会計 は記録する(上乗せ分の支出の累計は本体と同じ)
    np.testing.assert_allclose(ds["gap_spending"], base["gap_spending"])
    assert (ds["gap"].isel(period=-1) != 0).all()


class _DecomposeFit(_LagFit):
    """decompose を、simulate と同じ経路(1期ごとの処理を通す)の組の平均として返す偽物。"""

    def decompose(self, futures, step_hook=None):
        self.hook = step_hook
        paths = self.simulate(futures, step_hook)
        return {s: xr.Dataset({"path": p.mean("draw")}) for s, p in paths.items()}


def test_decompose_scenarios_passes_the_same_step_as_project():
    history = _history()
    ds = pj.project(_LagFit(_model_last(history)), SPECS, history, _inputs(), BASE, ELASTICITY, log100, dummy_series)
    fit = _DecomposeFit(_model_last(history))
    parts = pj.decompose_scenarios(fit, SPECS, history, _inputs(), BASE, ELASTICITY, log100, dummy_series)
    assert fit.hook is not None and set(parts) == {"A", "B"}
    # 予算の制約で置き換えたシナリオBの債務残高が、予測と同じになる(経路は組の平均。モデルに入れる形で比べる)
    expected = (100 * np.log(_lv(ds, "B", "debt"))).mean(axis=0)
    np.testing.assert_allclose(parts["B"]["path"].sel(variable="debt").to_numpy(), expected)
    # 置き換えない場合は、VARの経路のまま
    var_only = pj.decompose_scenarios(
        _DecomposeFit(_model_last(history)), SPECS, history, _inputs(), BASE, ELASTICITY, log100, dummy_series,
        pj.ProjectionOptions(replace_debt_b=False),
    )
    np.testing.assert_allclose(var_only["B"]["path"].sel(variable="debt"), var_only["A"]["path"].sel(variable="debt"))


def test_check_fit():
    pj.check_fit("abc", "abc")
    with pytest.raises(pj.FitMismatchError, match="forecast の記録"):
        pj.check_fit("abc", "xyz")
