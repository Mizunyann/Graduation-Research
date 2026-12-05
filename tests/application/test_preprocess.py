"""preprocess 段階(application/preprocess.py)のテスト。

偽のプラグインと偽の季節調整を使い、手順の決まりが守られているかを確かめる。
"""

import numpy as np
import pandas as pd
import pytest

from application import preprocess
from application.ports import SeasonalAdjustment
from core.dummies import DUMMIES
from core.period import quarters
from core.timeline import FULL_SAMPLE
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from fakes import (
    FakeDataSource,
    FakeProjectedPlugin,
    FakeTreatmentPlugin,
    FakeVariablePlugin,
)


def spec(name, role=Role.ENDOGENOUS, form=Form.LOG100, seasonal=Seasonal.NONE):
    return VariableSpec(name=name, label=name, role=role, form=form, seasonal=seasonal, unit="兆円")


def history(name, start="1990Q1", end="2026Q2"):
    index = quarters(start, end)
    return pd.Series(np.arange(1.0, len(index) + 1), index=index, name=name)


class FakeAdjuster:
    """季節調整の偽物。値を2倍にし、決まった p 値を返す。呼ばれた系列を記録する。"""

    def __init__(self, pvalue):
        self.pvalue = pvalue
        self.calls: list[pd.Series] = []

    def __call__(self, series):
        self.calls.append(series)
        return SeasonalAdjustment(
            adjusted=series * 2,
            qs_pvalue=self.pvalue,
            arima_model="(0 1 1)(0 1 1)",
            log_transform=True,
            outliers=("LS2008.4",),
        )


def log100(series):
    return 100 * np.log(series)


def dummy_series(dummy, index):
    return pd.Series((index == dummy.quarter).astype(int), index=index, name=dummy.spec.name)


SOURCES = {"boj": FakeDataSource("boj", {}), "cbo": FakeDataSource("cbo", {})}


def run(plugins, adjuster=None):
    written = []
    result = preprocess.run(
        plugins,
        SOURCES,
        seasonal_adjust=adjuster or FakeAdjuster(0.5),
        log100=log100,
        dummy_series=dummy_series,
        write=written.append,
    )
    assert written == [result]
    return result


def test_tables_have_full_sample_and_columns_in_order():
    plugins = [
        FakeVariablePlugin(spec("gdp"), history("gdp")),
        FakeVariablePlugin(spec("rate", form=Form.LEVEL), history("rate")),
    ]
    result = run(plugins)
    assert result.levels.index.equals(FULL_SAMPLE)
    assert list(result.levels.columns) == ["gdp", "rate"]
    assert list(result.model.columns) == ["gdp", "rate", *(d.spec.name for d in DUMMIES)]
    assert list(result.seasonal.index) == ["gdp", "rate"]


def test_history_is_cut_to_full_sample_before_seasonal_adjustment():
    adjuster = FakeAdjuster(0.5)
    run([FakeVariablePlugin(spec("cpi", seasonal=Seasonal.X13), history("cpi"))], adjuster)
    assert adjuster.calls[0].index.equals(FULL_SAMPLE)


def test_form_is_applied_after_seasonal_adjustment():
    result = run([FakeVariablePlugin(spec("cpi", seasonal=Seasonal.X13), history("cpi"))])
    level = history("cpi").reindex(FULL_SAMPLE) * 2
    pd.testing.assert_series_equal(result.levels["cpi"], level)
    pd.testing.assert_series_equal(result.model["cpi"], 100 * np.log(level))


@pytest.mark.parametrize(
    ("seasonal", "pvalue", "adjusted"),
    [
        (Seasonal.X13, 0.9, True),  # 自分でかける変数は p 値によらずかける
        (Seasonal.QS_TEST, 0.049, True),
        (Seasonal.QS_TEST, 0.05, False),  # 5% ちょうどは有意でない
    ],
)
def test_seasonal_adjustment_follows_the_declaration(seasonal, pvalue, adjusted):
    result = run([FakeVariablePlugin(spec("debt", seasonal=seasonal), history("debt"))], FakeAdjuster(pvalue))
    record = result.seasonal.loc["debt"]
    assert record["adjusted"] == adjusted
    assert record["qs_pvalue"] == pvalue
    assert record["outliers"] == "LS2008.4"
    expected = history("debt").reindex(FULL_SAMPLE) * (2 if adjusted else 1)
    pd.testing.assert_series_equal(result.levels["debt"], expected)


@pytest.mark.parametrize("seasonal", [Seasonal.PUBLISHED, Seasonal.COMPONENTS, Seasonal.NONE])
def test_x13_is_not_run_for_published_or_none(seasonal):
    adjuster = FakeAdjuster(0.0)
    result = run([FakeVariablePlugin(spec("gdp", seasonal=seasonal), history("gdp"))], adjuster)
    assert adjuster.calls == []
    record = result.seasonal.loc["gdp"]
    assert not record["adjusted"]
    assert pd.isna(record["qs_pvalue"]) and pd.isna(record["arima_model"])


def test_plugin_receives_only_declared_sources():
    plugin = FakeVariablePlugin(spec("gdp"), history("gdp"), sources=("boj",))
    run([plugin])
    assert plugin.received == [frozenset({"boj"})]


@pytest.mark.parametrize(
    "bad_history",
    [
        history("gdp", start="1995Q1"),  # 全期間を覆っていない
        history("gdp").drop(pd.Period("2008Q4", freq="Q-DEC")),  # 途中が欠けている
        history("other"),  # 名前が違う
        history("gdp").set_axis(quarters("1990Q1", "2026Q2").asfreq("M", how="end")),  # 四半期でない
    ],
)
def test_bad_history_is_rejected(bad_history):
    with pytest.raises(ValueError):
        run([FakeVariablePlugin(spec("gdp"), bad_history)])


def test_nan_inside_full_sample_is_rejected():
    values = history("gdp")
    values[pd.Period("2008Q4", freq="Q-DEC")] = np.nan
    with pytest.raises(ValueError, match="2008Q4"):
        run([FakeVariablePlugin(spec("gdp"), values)])


def test_registration_rules():
    good_exog = FakeProjectedPlugin(spec("oil", role=Role.EXOGENOUS), history("oil"))
    good_treat = FakeTreatmentPlugin(spec("spend", role=Role.TREATMENT), history("spend"))
    run([good_exog, good_treat])  # 決まりに合うものは通る

    with pytest.raises(TypeError):
        run([FakeVariablePlugin(spec("oil", role=Role.EXOGENOUS), history("oil"))])
    with pytest.raises(TypeError):
        run([FakeProjectedPlugin(spec("spend", role=Role.TREATMENT), history("spend"))])
    with pytest.raises(ValueError):
        run([FakeVariablePlugin(spec("gdp"), history("gdp"))] * 2)
    with pytest.raises(ValueError):
        name = DUMMIES[0].spec.name
        run([FakeVariablePlugin(spec(name), history(name))])
    with pytest.raises(ValueError):
        run([FakeVariablePlugin(spec("gdp"), history("gdp"), sources=("unknown",))])
    with pytest.raises(ValueError):
        run([])


def test_component_adjustments_are_added_after_the_variable():
    component = SeasonalAdjustment(
        adjusted=history("x"), qs_pvalue=0.01, arima_model="(0 1 1)(0 1 1)", log_transform=False, outliers=()
    )
    plugins = [
        FakeProjectedPlugin(
            spec("foreign", role=Role.EXOGENOUS, seasonal=Seasonal.COMPONENTS),
            history("foreign"),
            components={"PHL": component, "CHN": component},
        ),
        FakeVariablePlugin(spec("gdp"), history("gdp")),
    ]
    result = run(plugins)
    assert list(result.seasonal.index) == ["foreign", "foreign:PHL", "foreign:CHN", "gdp"]
    row = result.seasonal.loc["foreign:PHL"]
    assert row["adjusted"] and row["qs_pvalue"] == 0.01 and row["seasonal"] == Seasonal.X13.value
    assert "foreign:PHL" not in result.levels.columns  # 記録だけで、系列には加えない


def test_excluded_components_are_listed_by_variable_component_and_quarter():
    q = FULL_SAMPLE[1:3]
    excluded = pd.DataFrame({"タイ": [0.05, 0.04], "ベトナム": [0.01, None]}, index=q)
    plugins = [
        FakeProjectedPlugin(spec("foreign", role=Role.EXOGENOUS), history("foreign"), excluded=excluded),
        FakeVariablePlugin(spec("gdp"), history("gdp")),
    ]
    result = run(plugins)
    rows = result.excluded
    assert list(rows.columns) == ["variable", "component", "quarter", "weight"]
    assert rows[["component", "quarter", "weight"]].values.tolist() == [
        ["タイ", q[0], 0.05],
        ["タイ", q[1], 0.04],
        ["ベトナム", q[0], 0.01],  # 外していない欄は行にしない
    ]
    assert set(rows["variable"]) == {"foreign"}
