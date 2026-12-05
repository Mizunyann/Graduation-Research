"""IMF の世界経済見通しの取得先(adapters/sources/providers/overseas/imf_weo.py)のテスト。

見本は実際の応答(属性をすべて付けた SDMX-JSON、2026年10月版)をそのまま使う。
"""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.overseas.imf_weo import (
    BASE_URL,
    PARAMS,
    VERSION,
    ImfWeoFormatError,
    ImfWeoSource,
)

FIXTURES = Path(__file__).parents[4] / "fixtures" / "imf_weo"
_DATA = {k: json.loads((FIXTURES / f"{k}.json").read_text(encoding="utf-8")) for k in ("gdp", "apsp")}


@pytest.fixture
def source(tmp_path):
    (tmp_path / "imf_weo").mkdir()
    return ImfWeoSource(tmp_path)


def fixture_data(key: str) -> dict:
    return copy.deepcopy(_DATA[key])


def place(tmp_path, key: str, data: dict) -> None:
    (tmp_path / "imf_weo" / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")


def structure(data: dict) -> dict:
    return data["data"]["structures"][0]


def dataset(data: dict) -> dict:
    return data["data"]["dataSets"][0]


def position(declared: list[dict], name: str) -> int:
    return [a["id"] for a in declared].index(name)


def year_index(data: dict, year: str) -> str:
    times = [v["value"] for v in structure(data)["dimensions"]["observation"][0]["values"]]
    return str(times.index(year))


def test_items_declare_version():
    assert set(ImfWeoSource.items) == {"gdp", "apsp"}
    gdp = ImfWeoSource.items["gdp"]
    assert gdp.url == f"{BASE_URL}/USA+CHN+G998+GBR+KOR+TWN+THA+SGP+MYS+VNM+IDN+PHL.NGDP_RPCH.A"
    assert gdp.params == PARAMS and gdp.version == VERSION == "2026年10月版"
    assert ImfWeoSource.items["apsp"].url == f"{BASE_URL}/G001.POILAPSP.A"


def test_gdp_returns_countries_in_declared_order(tmp_path, source):
    place(tmp_path, "gdp", fixture_data("gdp"))
    df = source.load("gdp")
    assert list(df.columns) == ["USA", "CHN", "G998", "GBR", "KOR", "TWN", "THA", "SGP", "MYS", "VNM", "IDN", "PHL"]
    assert df.index.equals(pd.period_range("1980", "2031", freq="Y"))
    assert df.loc[pd.Period("2025", "Y"), "G998"] == 1.478684
    assert not df.isna().any().any()


def test_apsp_returns_oil_price(tmp_path, source):
    place(tmp_path, "apsp", fixture_data("apsp"))
    df = source.load("apsp")
    assert list(df.columns) == ["POILAPSP"]
    assert df.loc[pd.Period("2026", "Y"), "POILAPSP"] == 95.735426
    assert df.index[-1] == pd.Period("2031", "Y")


def test_not_sdmx_json_is_rejected(tmp_path, source):
    place(tmp_path, "apsp", {"status": 500})
    with pytest.raises(ImfWeoFormatError, match="SDMX-JSON の応答の形でない"):
        source.load("apsp")


def test_missing_country_is_rejected(tmp_path, source):
    # 原油価格の応答を gdp の key に置いた場合
    place(tmp_path, "gdp", fixture_data("apsp"))
    with pytest.raises(ImfWeoFormatError, match="系列が宣言と食い違う"):
        source.load("gdp")


def test_other_publication_is_rejected(tmp_path, source):
    data = fixture_data("apsp")
    i = position(structure(data)["attributes"]["dataSet"], "PUBLICATION_DATE")
    dataset(data)["attributes"][i] = ["2027-04-14T02:00:00Z"]
    place(tmp_path, "apsp", data)
    with pytest.raises(ImfWeoFormatError, match="公表日が 2027-04-14T02:00:00Z"):
        source.load("apsp")


def test_other_unit_is_rejected(tmp_path, source):
    data = fixture_data("apsp")
    i = position(structure(data)["attributes"]["dimensionGroup"], "UNIT")
    structure(data)["attributes"]["dimensionGroup"][i]["values"] = [{"id": "USD"}]
    place(tmp_path, "apsp", data)
    with pytest.raises(ImfWeoFormatError, match="単位が"):
        source.load("apsp")


def test_other_scale_is_rejected(tmp_path, source):
    data = fixture_data("apsp")
    i = position(structure(data)["attributes"]["series"], "SCALE")
    structure(data)["attributes"]["series"][i]["values"] = [{"id": "6"}]
    place(tmp_path, "apsp", data)
    with pytest.raises(ImfWeoFormatError, match="倍率が 6"):
        source.load("apsp")


def test_gap_is_rejected(tmp_path, source):
    data = fixture_data("apsp")
    (body,) = dataset(data)["series"].values()
    del body["observations"][year_index(data, "2000")]
    place(tmp_path, "apsp", data)
    with pytest.raises(ImfWeoFormatError, match="1999 の次が 2001"):
        source.load("apsp")


def test_other_last_year_is_rejected(tmp_path, source):
    data = fixture_data("apsp")
    (body,) = dataset(data)["series"].values()
    del body["observations"][year_index(data, "2031")]
    place(tmp_path, "apsp", data)
    with pytest.raises(ImfWeoFormatError, match="最後の年が 2030"):
        source.load("apsp")


def test_null_value_is_rejected(tmp_path, source):
    data = fixture_data("apsp")
    (body,) = dataset(data)["series"].values()
    body["observations"][year_index(data, "2026")][0] = None
    place(tmp_path, "apsp", data)
    with pytest.raises(ImfWeoFormatError, match="2026 の値"):
        source.load("apsp")
