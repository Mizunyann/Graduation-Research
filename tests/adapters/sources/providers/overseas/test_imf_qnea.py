"""IMF の取得先(adapters/sources/providers/overseas/imf_qnea.py)のテスト。

見本は実際のタイの応答(SDMX-JSON、2003Q1〜2026Q2)をそのまま使う。
"""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.overseas.imf_qnea import BASE_URL, ImfQneaFormatError, ImfQneaSource

FIXTURE = Path(__file__).parents[4] / "fixtures" / "imf_qnea" / "THA.json"
_DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def source(tmp_path):
    (tmp_path / "imf_qnea").mkdir()
    return ImfQneaSource(tmp_path)


def fixture_data() -> dict:
    return copy.deepcopy(_DATA)


def place(tmp_path, data: dict, key: str = "THA") -> None:
    (tmp_path / "imf_qnea" / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")


def structure(data: dict) -> dict:
    return data["data"]["structures"][0]


def series(data: dict) -> dict:
    (body,) = data["data"]["dataSets"][0]["series"].values()
    return body


def attribute_position(data: dict, name: str) -> int:
    ids = [a["id"] for a in structure(data)["attributes"]["series"]]
    return ids.index(name)


def test_items_are_one_per_country():
    assert set(ImfQneaSource.items) == {"PHL", "THA"}
    assert ImfQneaSource.items["PHL"].url == f"{BASE_URL}/PHL.B1GQ.Q.NSA.XDC.Q"
    item = ImfQneaSource.items["THA"]
    assert item.file == "THA.json" and item.params == {} and item.version is None


def test_load_returns_country_series(tmp_path, source):
    place(tmp_path, fixture_data())
    df = source.load("THA")
    assert list(df.columns) == ["THA"]
    assert df.index.equals(pd.period_range("2003Q1", "2026Q2", freq="Q"))
    assert df.loc[pd.Period("2003Q1", "Q"), "THA"] == 1487800000000
    assert df.loc[pd.Period("2026Q2", "Q"), "THA"] == 2932896000000
    assert df.dtypes.eq(float).all()


def test_not_sdmx_json_is_rejected(tmp_path, source):
    place(tmp_path, {"status": 500, "message": "Internal Server Error"})
    with pytest.raises(ImfQneaFormatError, match="SDMX-JSON の応答の形でない"):
        source.load("THA")


def test_other_country_is_rejected(tmp_path, source):
    place(tmp_path, fixture_data(), key="PHL")
    with pytest.raises(ImfQneaFormatError, match="系列が宣言と食い違う"):
        source.load("PHL")


def test_other_adjustment_is_rejected(tmp_path, source):
    data = fixture_data()
    for d in structure(data)["dimensions"]["series"]:
        if d["id"] == "S_ADJUSTMENT":
            d["values"] = [{"id": "NSA"}]
    place(tmp_path, data)
    with pytest.raises(ImfQneaFormatError, match="系列が宣言と食い違う"):
        source.load("THA")


def test_two_series_are_rejected(tmp_path, source):
    data = fixture_data()
    sets = data["data"]["dataSets"][0]["series"]
    sets["0:0:0:1:0:0"] = copy.deepcopy(next(iter(sets.values())))
    place(tmp_path, data)
    with pytest.raises(ImfQneaFormatError, match="系列が1つでない"):
        source.load("THA")


def test_other_scale_is_rejected(tmp_path, source):
    data = fixture_data()
    i = attribute_position(data, "SCALE")
    structure(data)["attributes"]["series"][i]["values"] = [{"id": "6"}]
    place(tmp_path, data)
    with pytest.raises(ImfQneaFormatError, match="単位の倍率が 6"):
        source.load("THA")


def test_other_reference_year_is_rejected(tmp_path, source):
    data = fixture_data()
    series(data)["attributes"][attribute_position(data, "REFERENCE_PERIOD_REPORTED")] = "2018"
    place(tmp_path, data)
    with pytest.raises(ImfQneaFormatError, match="基準年が 2018"):
        source.load("THA")


def test_gap_is_rejected(tmp_path, source):
    data = fixture_data()
    del series(data)["observations"]["5"]  # 2004Q2
    place(tmp_path, data)
    with pytest.raises(ImfQneaFormatError, match="2004Q1 の次が 2004Q3"):
        source.load("THA")


def test_null_value_is_rejected(tmp_path, source):
    data = fixture_data()
    series(data)["observations"]["5"][0] = None
    place(tmp_path, data)
    with pytest.raises(ImfQneaFormatError, match="2004Q2 の値"):
        source.load("THA")


def test_unknown_observation_index_is_rejected(tmp_path, source):
    data = fixture_data()
    series(data)["observations"]["999"] = ["1", None, 0, None, 0]
    place(tmp_path, data)
    with pytest.raises(ImfQneaFormatError, match="観測の番号「999」"):
        source.load("THA")
