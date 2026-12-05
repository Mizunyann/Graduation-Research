"""describe 段階(application/describe.py)のテスト。

図と表を書く部品は、受け取ったものを記録するだけの関数に差し替える。
"""

import numpy as np
import pandas as pd
import pytest

from application import describe
from application.preprocess import EXCLUDED_COLUMNS, SEASONAL_COLUMNS
from core.dummies import DUMMIES
from core.period import quarters
from core.timeline import SELECTION, TEST
from core.variable_spec import Form, Role, Seasonal, VariableSpec

INDEX = quarters("2000Q1", "2000Q4")


def spec(name, role=Role.ENDOGENOUS, form=Form.LOG100, unit="兆円"):
    return VariableSpec(name, f"{name}の名前", role, form, Seasonal.NONE, unit)


def excluded_rows():
    """oil の構成要素 A を 1994Q2〜1995Q2 と 1995Q4 に、B を 1995Q2 に外した見本。"""
    rows = [["oil", "A", pd.Period(q, "Q"), w] for q, w in
            [("1994Q2", 0.05), ("1994Q3", 0.05), ("1994Q4", 0.05), ("1995Q1", 0.04), ("1995Q2", 0.04), ("1995Q4", 0.04)]]
    rows.append(["oil", "B", pd.Period("1995Q2", "Q"), 0.01])
    return pd.DataFrame(rows, columns=list(EXCLUDED_COLUMNS))


EXCLUDED = excluded_rows()

SPECS = [
    spec("gdp"),
    spec("rate", form=Form.LEVEL, unit="%"),
    spec("oil", role=Role.EXOGENOUS),
    spec("spend", role=Role.TREATMENT),
]


@pytest.fixture
def levels():
    return pd.DataFrame(
        {
            "gdp": [100.0, 102.0, 101.0, 105.0],
            "rate": [1.0, 1.5, 0.5, 1.0],
            "oil": [20.0, 30.0, 40.0, 50.0],
            "spend": [1.0, 2.0, 3.0, 4.0],
        },
        index=INDEX,
    )


@pytest.fixture
def model(levels):
    out = levels.copy()
    for name in ("gdp", "oil", "spend"):
        out[name] = 100 * np.log(levels[name])
    out["dummy"] = 0  # ダミー変数の列は記述統計に入れない
    return out


@pytest.fixture
def seasonal():
    rows = {
        "gdp": [Seasonal.PUBLISHED.value, np.nan, False, np.nan, np.nan, np.nan],
        "rate": [Seasonal.QS_TEST.value, 0.0123, True, "(0 1 1)(0 1 1)", False, "LS2000.2"],
        "oil": [Seasonal.COMPONENTS.value, np.nan, False, np.nan, np.nan, np.nan],
        "oil:USA": [Seasonal.X13.value, 0.0, True, "(1 1 0)(0 1 1)", True, np.nan],
        "spend": [Seasonal.NONE.value, np.nan, False, np.nan, np.nan, np.nan],
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(SEASONAL_COLUMNS))


def test_summary_values_match_hand_calculation(levels, model):
    summary = describe.summarize(levels, model, SPECS)
    assert list(summary.index) == ["gdp", "rate", "oil", "spend"]
    assert tuple(summary.columns) == describe.SUMMARY_COLUMNS
    rate = summary.loc["rate"]
    assert (rate["label"], rate["role"], rate["unit"], rate["form"]) == (
        "rateの名前",
        "内生変数",
        "%",
        "水準",
    )
    assert (rate["start"], rate["end"], rate["n"]) == ("2000Q1", "2000Q4", 4)
    assert rate["mean"] == pytest.approx(1.0)
    # 偏差 0, 0.5, -0.5, 0 → 平方和 0.5 を n−1=3 で割る
    assert rate["sd"] == pytest.approx(np.sqrt(0.5 / 3))
    assert (rate["min"], rate["max"]) == (0.5, 1.5)
    # 水準の変数の前期差：0.5, -1.0, 0.5
    assert rate["diff_mean"] == pytest.approx(0.0)
    assert rate["diff_sd"] == pytest.approx(np.sqrt((0.25 + 1.0 + 0.25) / 2))
    # 自然対数の100倍の変数の前期差は、model.csv の値の差(おおよその前期比)
    gdp_diff = np.diff(100 * np.log([100.0, 102.0, 101.0, 105.0]))
    assert summary.loc["gdp", "diff_mean"] == pytest.approx(gdp_diff.mean())
    assert summary.loc["gdp", "diff_sd"] == pytest.approx(gdp_diff.std(ddof=1))
    assert summary.loc["gdp", "mean"] == pytest.approx(102.0)


def test_summary_rejects_missing_column_or_value(levels, model):
    with pytest.raises(ValueError, match="列がない"):
        describe.summarize(levels.drop(columns="oil"), model, SPECS)
    broken = levels.copy()
    broken.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match="欠けた値"):
        describe.summarize(broken, model, SPECS)


def test_seasonal_table_labels_components_and_words(seasonal):
    table = describe.seasonal_table(seasonal, SPECS).table
    assert list(table["変数"]) == [
        "gdpの名前",
        "rateの名前",
        "oilの名前",
        "oilの名前(USA)",
        "spendの名前",
    ]
    assert list(table["区分"]) == ["公表値", "検定で決める", "構成要素ごと", "自分でかける", "かけない"]
    assert list(table["自分でかけたか"]) == ["かけない", "かけた", "かけない", "かけた", "かけない"]
    assert list(table["対数"]) == ["", "とらない", "", "とった", ""]
    # x13as は p 値を小数4桁で出すため、0.0000 は「<0.0001」と書く
    assert describe.seasonal_table(seasonal, SPECS).lower_bounds == {"QS検定のp値": 1e-4}
    assert set(describe.seasonal_table(seasonal, SPECS).widths) == {"変数", "外れ値"}


def test_seasonal_table_rejects_unknown_variable(seasonal):
    with pytest.raises(ValueError, match="宣言にない変数"):
        describe.seasonal_table(seasonal.rename(index={"rate": "unknown"}), SPECS)


def test_dummy_table_lists_all_dummies():
    table = describe.dummy_table().table
    assert len(table) == len(DUMMIES)
    lehman = table.iloc[1]
    assert list(lehman) == ["リーマンショック", "2008年9月15日", "リーマン・ブラザーズの破綻", "2008Q4"]


def test_run_writes_summary_figures_and_tables(levels, model, seasonal):
    written = {}
    plots = []

    def plot(name, data, specs, spans):
        plots.append((name, list(data.columns), [s.name for s in specs], spans))

    summary = describe.run(
        SPECS,
        levels=levels,
        model=model,
        seasonal=seasonal,
        excluded=EXCLUDED,
        plot=plot,
        write_summary=lambda t: written.setdefault("summary.csv", t),
        write_table=lambda t: written.setdefault(t.name, t),
    )
    pd.testing.assert_frame_equal(written["summary.csv"], summary)
    assert [(name, columns, names) for name, columns, names, _ in plots] == [
        ("endogenous", ["gdp", "rate"], ["gdp", "rate"]),
        ("exogenous", ["oil"], ["oil"]),
        ("treatment", ["spend"], ["spend"]),
    ]
    spans = plots[0][3]
    assert [(s.label, s.start, s.end) for s in spans] == [
        ("選定期間", SELECTION[0], SELECTION[-1]),
        ("テスト期間", TEST[0], TEST[-1]),
    ]
    assert sorted(written) == [
        "dummies", "excluded_oil", "excluded_oil_periods", "seasonal", "summary", "summary.csv"
    ]
    # 小数の列には、すべて桁数が決まっている(LaTeX の部品は桁数のない小数の列をエラーにする)
    for name in ("summary", "seasonal", "dummies", "excluded_oil", "excluded_oil_periods"):
        table = written[name]
        floats = [c for c in table.table.columns if table.table[c].dtype == float]
        assert sorted(floats) == sorted(table.decimals)


def test_run_skips_role_without_variables(levels, model, seasonal):
    plots = []
    specs = SPECS[:3]
    describe.run(
        specs,
        levels=levels,
        model=model,
        seasonal=seasonal.drop(index="spend"),
        excluded=EXCLUDED,
        plot=lambda name, *_: plots.append(name),
        write_summary=lambda t: None,
        write_table=lambda t: None,
    )
    assert plots == ["endogenous", "exogenous"]


def test_excluded_tables_summarize_periods_and_weights():
    summary, periods = describe.excluded_tables(EXCLUDED, SPECS)
    assert summary.name == "excluded_oil" and periods.name == "excluded_oil_periods"
    assert summary.table.values.tolist() == [
        ["A", "1994Q2〜1995Q2・1995Q4", 4.0, 5.0],  # 続いていない期間は分けて書く
        ["B", "1995Q2", 1.0, 1.0],
    ]
    # 年が変わるところと、外した組や重みが変わるところで区間を分ける
    table = periods.table
    assert table["期間"].tolist() == ["1994Q2〜1994Q4", "1995Q1", "1995Q2", "1995Q4"]
    assert table["合計(%)"].tolist() == pytest.approx([5.0, 4.0, 5.0, 4.0])
    assert np.isnan(table.loc[0, "B(%)"])  # 外していない欄は空にする
    with pytest.raises(ValueError, match="宣言にない変数"):
        describe.excluded_tables(EXCLUDED.assign(variable="none"), SPECS)


def test_summary_table_groups_columns_and_wraps_names(levels, model):
    """記述統計の表は、元の単位と前期差で列をまとめた2段の見出しにし、変数の名前を折り返す。"""
    table = describe.summary_table(describe.summarize(levels, model, SPECS), SPECS)
    assert table.groups["平均"] == ("元の単位", "平均")
    assert table.groups["前期差の平均"] == ("前期差", "平均")
    assert set(table.widths) == {"変数", "単位"}
