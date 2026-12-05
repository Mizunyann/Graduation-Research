"""application/scenario_inputs.py のテスト(Research-Spec.md 5章)。

上乗せ分と伸び率の値そのものは tests/core/test_scenario.py で仕様書の表と比べている。ここでは、
プラグインが作る2026年度の残りから延長分を作り、入れ先の処置変数に上乗せ分を割り当てる手順を確かめる。
"""

import numpy as np
import pandas as pd
import pytest

from application import scenario_inputs as si
from core import scenario as sc
from core.period import quarters
from core.scenario import Category, Destination
from core.timeline import COMMON, FORECAST
from core.variable_spec import Form, Role, Seasonal, VariableSpec
from fakes import FakeTreatmentPlugin, scenario_sources

TOL = 0.005


def spec(name, unit="兆円"):
    return VariableSpec(name=name, label=name, role=Role.TREATMENT, form=Form.LOG100, seasonal=Seasonal.NONE, unit=unit)


def levels():
    index = quarters("2025Q1", "2026Q2")
    return pd.DataFrame({"spend": np.linspace(1.0, 1.5, len(index)), "invest": np.linspace(7.0, 8.0, len(index))}, index=index)


def plugins(**overrides):
    destinations = {"spend": Destination.INDUSTRY_SPENDING, "invest": Destination.PUBLIC_INVESTMENT}
    destinations.update(overrides)
    lv = levels()
    return [FakeTreatmentPlugin(spec(name), lv[name], destination=d) for name, d in destinations.items()]


def make(plugin_list=None, **kwargs):
    sources = scenario_sources()
    return si.treatment_paths(
        plugin_list if plugin_list is not None else plugins(),
        levels(),
        sources,
        si.outlook_growth(sources),
        si.roadmap_items(sources),
        si.existing_frameworks(sources),
        **kwargs,
    )


def test_extension_starts_from_plugin_common_values():
    inputs = make()
    growth = si.outlook_growth(scenario_sources())
    for name in ("spend", "invest"):
        path = inputs.paths[name]
        assert path.extension.index.equals(FORECAST)
        common = pd.Series(levels()[name].iloc[-1], index=COMMON)
        pd.testing.assert_series_equal(path.extension, sc.extend(common, growth).rename(name))


def test_addon_goes_to_declared_destination():
    inputs = make()
    assert list(inputs.addon_annual.columns) == ["spend", "invest"]
    assert list(inputs.addon_annual.index) == list(range(2027, 2032))
    # 仕様書5章の表(中心)：産業向け政府支出 5.13、公的固定資本形成 1.94(2031年度は1.35)
    assert inputs.addon_annual["spend"].to_numpy() == pytest.approx([5.13] * 5, abs=TOL)
    assert inputs.addon_annual["invest"].to_numpy() == pytest.approx([1.94] * 4 + [1.35], abs=TOL)
    for name in ("spend", "invest"):
        addon = inputs.paths[name].addon
        assert (addon[COMMON] == 0).all()
        assert addon["2027Q2"] == pytest.approx(inputs.addon_annual.loc[2027, name] / 4)
        assert addon["2032Q1"] == pytest.approx(inputs.addon_annual.loc[2031, name] / 4)


def test_passes_shares_and_weights_to_core():
    """感度分析は同じ関数を、替えた割合・重みで呼ぶ。"""
    low = {Category.PUBLIC: 0.8, Category.RESEARCH: 0.4, Category.COMMERCIAL_AI: 0.2, Category.COMMERCIAL_OTHER: 0.1}
    assert make(shares=low).addon_annual.sum(axis=1).loc[2027] == pytest.approx(4.55, abs=TOL)
    front = make(first_weight=1.5, last_weight=0.5).addon_annual.sum(axis=1)
    assert front.loc[2027] == pytest.approx(11.31, abs=TOL)


def test_rejects_wrong_destinations_and_units():
    with pytest.raises(ValueError, match="2つある"):
        make(plugins(invest=Destination.INDUSTRY_SPENDING))
    with pytest.raises(ValueError, match="入れ先に処置変数がない"):
        make(plugins()[:1])
    with pytest.raises(ValueError, match="対象外"):
        make(plugins(invest=Destination.EXCLUDED))
    other_unit = [FakeTreatmentPlugin(spec("spend", unit="10億円"), levels()["spend"]), plugins()[1]]
    with pytest.raises(ValueError, match="単位"):
        make(other_unit)


def test_reads_source_tables():
    sources = scenario_sources()
    growth = si.outlook_growth(sources)
    assert list(growth.index) == list(range(2027, 2032))
    assert growth.to_numpy() == pytest.approx([2.50, 2.32, 2.32, 2.22, 2.18], abs=TOL)
    items = {item.key: item for item in si.roadmap_items(sources)}
    assert items[("防衛産業", "艦艇")].amount is None and items[("防衛産業", "艦艇")].end_fiscal_year is None
    assert items[("防災・国土強靱化", "防災技術")].end_fiscal_year == 2030
    frameworks = {fw.name: fw.annual for fw in si.existing_frameworks(sources)}
    assert frameworks == {"AI・半導体産業基盤強化フレーム": pytest.approx(10 / 7), "GX経済移行債": 2.0}
