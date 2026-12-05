"""core/scenario.py のテスト(Research-Spec.md 5章、5.1節)。

伸び率と上乗せ分の額は出典のデータから計算した値であるため、仕様書に書いた入力(5章の表と、
tests/fixtures/roadmap_items.csv に書き写した5.1節の表)を使って、計算の手順が動くかを確かめる
のにとどめる。仕様書の値は小数第2位までであるため、0.005 までの差は許す。食い違ったときは、
コードを仕様書に合わせて直さず、どちらが誤っているかを調べる。
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import scenario as sc
from core.period import quarters
from core.scenario import Category, Destination, ExistingFramework, RoadmapItem
from core.timeline import COMMON, FORECAST
from run_config.load import load

FIXTURE = Path(__file__).parents[1] / "fixtures" / "roadmap_items.csv"
TOL = 0.005
YEARS = range(2027, 2032)


def _read_fixture() -> list[dict[str, str]]:
    with open(FIXTURE, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def _items() -> list[RoadmapItem]:
    return [
        RoadmapItem(
            row["field"],
            row["name"],
            float(row["amount"]) if row["amount"] else None,
            int(row["end_fiscal_year"]) if row["end_fiscal_year"] else None,
        )
        for row in _read_fixture()
    ]


# 5章の上乗せ分の作り方の5.(10兆円を7年、20兆円を10年)
FRAMEWORKS = [
    ExistingFramework("AI・半導体産業基盤強化フレーム", 10.0, 7),
    ExistingFramework("GX経済移行債", 20.0, 10),
]


# ---------------------------------------------------------------------------
# 区分と入れ先(5.1節の表と ITEM_RULES の対応。規則だけで決まる)
# ---------------------------------------------------------------------------


def test_fixture_rules_match_item_rules():
    for row in _read_fixture():
        key = (row["field"], row["name"])
        if row["destination"] == "重複":
            assert key in sc.DUPLICATE_ITEMS
        elif row["destination"] == "除く":
            assert key in sc.ITEMS_WITHOUT_AMOUNT
        else:
            rule = sc.ITEM_RULES[key]
            assert rule.category is Category(row["category"])
            assert rule.destination is Destination(row["destination"])


# ---------------------------------------------------------------------------
# 四半期への入れ方と内訳
# ---------------------------------------------------------------------------


def test_to_quarters_puts_a_quarter_of_each_year():
    annual = pd.Series([4.0, 8.0, 12.0, 16.0, 20.0], index=YEARS)
    q = sc.to_quarters(annual)
    assert q.index.equals(FORECAST)
    assert (q[COMMON] == 0).all()
    assert q[quarters("2027Q2", "2028Q1")].tolist() == [1.0] * 4
    assert q[quarters("2031Q2", "2032Q1")].tolist() == [5.0] * 4


def test_to_quarters_requires_all_years():
    with pytest.raises(ValueError):
        sc.to_quarters(pd.Series([1.0] * 4, index=range(2027, 2031)))


def test_scenario_path_total_and_index_check():
    ext = pd.Series([1.0, 2.0], index=quarters("2027Q2", "2027Q3"))
    add = pd.Series([0.5, 0.5], index=ext.index)
    assert sc.ScenarioPath(ext, add).total.tolist() == [1.5, 2.5]
    with pytest.raises(ValueError):
        sc.ScenarioPath(ext, add.iloc[:1])


# ---------------------------------------------------------------------------
# シナリオA
# ---------------------------------------------------------------------------


def test_growth_rates_match_spec_table():
    # 5章「伸び率の値」の表【照合】
    cpi = pd.Series([2.1, 2.2, 2.2, 2.1, 2.1], index=YEARS)
    wage = pd.Series([3.1, 2.5, 2.5, 2.4, 2.3], index=YEARS)
    g = sc.growth_rates(cpi, wage)
    np.testing.assert_allclose(g.to_numpy(), [2.50, 2.32, 2.32, 2.22, 2.18], atol=TOL)


def test_extend_steps_up_at_each_fiscal_year():
    common = pd.Series(100.0, index=COMMON)
    growth = pd.Series(10.0, index=YEARS)
    path = sc.extend(common, growth)
    assert path.index.equals(FORECAST)
    assert (path[COMMON] == 100.0).all()
    for k, fy in enumerate(YEARS, start=1):
        values = path[quarters(f"{fy}Q2", f"{fy + 1}Q1")]
        np.testing.assert_allclose(values, 100.0 * 1.1**k)


def test_extend_rejects_bad_inputs():
    growth = pd.Series(2.0, index=YEARS)
    with pytest.raises(ValueError):
        sc.extend(pd.Series([100.0, 101.0, 100.0], index=COMMON), growth)
    with pytest.raises(ValueError):
        sc.extend(pd.Series(100.0, index=COMMON), growth.iloc[:-1])


# ---------------------------------------------------------------------------
# シナリオB
# ---------------------------------------------------------------------------


def test_allocation_weights():
    even = sc.allocation_weights(2040)
    assert list(even.index) == list(range(2027, 2041))
    assert (even == 1.0).all()
    front = sc.allocation_weights(2040, 1.5, 0.5)
    assert front.iloc[0] == 1.5 and front.iloc[-1] == 0.5
    assert np.isclose(front.mean(), 1.0)
    with pytest.raises(ValueError):
        sc.allocation_weights(2040, 1.5, 1.0)


def _addon(shares=sc.CENTER_SHARES, first=1.0, last=1.0):
    return sc.addon(_items(), FRAMEWORKS, shares, first, last)


def _check_table(totals, ind_early, inv_early, ind_2031, inv_2031):
    ind = totals[Destination.INDUSTRY_SPENDING]
    inv = totals[Destination.PUBLIC_INVESTMENT]
    np.testing.assert_allclose(ind.loc[2027:2030], ind_early, atol=TOL)
    np.testing.assert_allclose(inv.loc[2027:2030], inv_early, atol=TOL)
    np.testing.assert_allclose(ind.loc[2031], ind_2031, atol=TOL)
    np.testing.assert_allclose(inv.loc[2031], inv_2031, atol=TOL)


def test_addon_center_matches_spec_table():
    # 5章「上乗せ分の値」の表の中心(5.13＋1.94＝7.07、2031年度は5.13＋1.35＝6.48)【照合】
    _check_table(_addon(), 5.13, 1.94, 5.13, 1.35)


def test_addon_low_and_high_match_spec_table():
    # 同じ表の低め・高め。割合は run.toml の値を用いる【照合】
    sens = load().sensitivity
    _check_table(_addon(sens.shares_low), 2.84, 1.72, 2.84, 1.20)
    _check_table(_addon(sens.shares_high), 6.97, 2.15, 6.97, 1.50)


def test_addon_front_loaded_matches_spec():
    # 5章の感度分析の3.(11.31、10.42、9.52、8.63、7.64兆円)【照合】
    totals = _addon(first=1.5, last=0.5)
    total = totals[Destination.INDUSTRY_SPENDING] + totals[Destination.PUBLIC_INVESTMENT]
    np.testing.assert_allclose(total.to_numpy(), [11.31, 10.42, 9.52, 8.63, 7.64], atol=TOL)


def test_addon_checks_items_against_rules():
    items = _items()
    with pytest.raises(ValueError):  # 行が足りない
        sc.addon(items[1:], FRAMEWORKS)
    with pytest.raises(ValueError):  # 一覧にない行
        sc.addon([*items, RoadmapItem("AI・半導体", "架空の製品", 1.0, 2040)], FRAMEWORKS)
    with pytest.raises(ValueError):  # 同じ行が2つ
        sc.addon([*items, items[0]], FRAMEWORKS)
    without = next(i for i in items if i.key in sc.ITEMS_WITHOUT_AMOUNT)
    with pytest.raises(ValueError):  # 累計額がないはずの行に額がある
        sc.addon([i for i in items if i != without] + [RoadmapItem(*without.key, 1.0, 2040)], FRAMEWORKS)
    with pytest.raises(ValueError):  # 既存の枠組みが足りない
        sc.addon(items, FRAMEWORKS[:1])
