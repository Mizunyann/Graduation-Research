"""シンガポール統計局の取得先(adapters/sources/providers/overseas/singstat.py)のテスト。

見本は実際の応答(2026年8月11日更新)を、GDP の行と産業の行1つ、先頭の8期(1975Q1〜1976Q4)に切ったもの。
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.overseas.singstat import URL, SingstatFormatError, SingstatSource

FIXTURE = Path(__file__).parents[4] / "fixtures" / "singstat" / "M015662.json"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "singstat").mkdir()
    return SingstatSource(tmp_path)


def fixture_data() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def gdp_row(data: dict) -> dict:
    return data["Data"]["row"][0]


def place(tmp_path, data: dict) -> None:
    (tmp_path / "singstat" / "M015662.json").write_text(json.dumps(data), encoding="utf-8")


def test_item_declares_table_and_version():
    item = SingstatSource.items["M015662"]
    assert set(SingstatSource.items) == {"M015662"}
    assert item.file == "M015662.json" and item.url == URL and item.version == "2026年8月11日更新"


def test_load_returns_gdp_row_only(tmp_path, source):
    place(tmp_path, fixture_data())
    df = source.load("M015662")
    assert list(df.columns) == ["GDP"]
    assert df.index.equals(pd.period_range("1975Q1", "1976Q4", freq="Q"))
    assert df.loc[pd.Period("1975Q1", "Q"), "GDP"] == 7546.0
    assert df.dtypes.eq(float).all()


def test_columns_out_of_order_are_sorted(tmp_path, source):
    data = fixture_data()
    gdp_row(data)["columns"].reverse()
    place(tmp_path, data)
    assert source.load("M015662").index[0] == pd.Period("1975Q1", "Q")


def test_not_a_response_is_rejected(tmp_path, source):
    place(tmp_path, {"error": "x"})
    with pytest.raises(SingstatFormatError, match="応答の形でない"):
        source.load("M015662")


def test_other_table_is_rejected(tmp_path, source):
    data = fixture_data()
    data["Data"]["id"] = "M015652"
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="表が M015652 で"):
        source.load("M015662")


def test_title_without_seasonal_adjustment_is_rejected(tmp_path, source):
    data = fixture_data()
    data["Data"]["title"] = data["Data"]["title"].replace(", Seasonally Adjusted", "")
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="Seasonally Adjusted がない"):
        source.load("M015662")


def test_other_update_is_rejected(tmp_path, source):
    data = fixture_data()
    data["Data"]["dataLastUpdated"] = "21/11/2026"
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="最終更新日が 21/11/2026 で、2026年8月11日更新"):
        source.load("M015662")


def test_missing_gdp_row_is_rejected(tmp_path, source):
    data = fixture_data()
    data["Data"]["row"] = data["Data"]["row"][1:]
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="行が1つだけある形でない\\(0 行\\)"):
        source.load("M015662")


def test_other_unit_is_rejected(tmp_path, source):
    data = fixture_data()
    gdp_row(data)["uoM"] = "Per Cent"
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="単位が「Per Cent」"):
        source.load("M015662")


def test_unreadable_period_is_rejected(tmp_path, source):
    data = fixture_data()
    gdp_row(data)["columns"][1]["key"] = "1975Q2"
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="期間「1975Q2」が読めない"):
        source.load("M015662")


def test_duplicated_period_is_rejected(tmp_path, source):
    data = fixture_data()
    gdp_row(data)["columns"].append({"key": "1975 2Q", "value": "1"})
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="1975Q2 が重なっている"):
        source.load("M015662")


def test_gap_is_rejected(tmp_path, source):
    data = fixture_data()
    del gdp_row(data)["columns"][3]
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="1975Q3 の次が 1976Q1"):
        source.load("M015662")


def test_other_first_period_is_rejected(tmp_path, source):
    data = fixture_data()
    del gdp_row(data)["columns"][0]
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="最初の期が 1975Q2 で"):
        source.load("M015662")


def test_non_numeric_value_is_rejected(tmp_path, source):
    data = fixture_data()
    gdp_row(data)["columns"][2]["value"] = "na"
    place(tmp_path, data)
    with pytest.raises(SingstatFormatError, match="1975Q3 の値「na」が数値でない"):
        source.load("M015662")
