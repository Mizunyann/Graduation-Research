"""法人企業統計の取得先(adapters/sources/providers/estat/estat_hojin.py)のテスト。

見本は実際の応答を、2009年1〜3月期〜7〜9月期の3期に切ったもの(表の説明は省き、字下げして保存した)。
はん用機械(154)は2009年4〜6月期からなので、1〜3月期は値がない。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adapters.sources.base import FetchError
from adapters.sources.providers.estat.estat_hojin import (
    API_URL,
    INDUSTRIES,
    ITEMS,
    EstatHojinFormatError,
    EstatHojinSource,
)

FIXTURE = Path(__file__).parents[4] / "fixtures" / "estat_hojin" / "capex.json"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "estat_hojin").mkdir()
    return EstatHojinSource(tmp_path)


def fixture_data() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def place(tmp_path, data: dict) -> None:
    (tmp_path / "estat_hojin" / "capex.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )


def values(data: dict) -> list[dict]:
    return data["GET_STATS_DATA"]["STATISTICAL_DATA"]["DATA_INF"]["VALUE"]


def test_item_declares_query():
    item = EstatHojinSource.items["capex"]
    assert item.file == "capex.json" and item.url == API_URL and item.version is None
    assert item.params == {
        "statsDataId": "0003060191",
        "cdCat01": "040,225",
        "cdCat02": "115,119,154,121,124,122,145,125,135,142,133",
        "cdCat03": "26",
    }
    assert "appId" not in item.params


def test_app_id_is_added_only_when_fetching(tmp_path):
    assert EstatHojinSource(tmp_path, app_id="secret").secret_params() == {"appId": "secret"}


def test_fetch_without_app_id_is_rejected(tmp_path):
    def never(url, params):
        raise AssertionError("ネットにつないではいけない")

    with pytest.raises(FetchError, match="ESTAT_APP_ID"):
        EstatHojinSource(tmp_path, downloader=never).fetch()


def test_load_returns_item_by_industry_table(tmp_path, source):
    place(tmp_path, fixture_data())
    df = source.load("capex")
    assert list(df.columns) == [(i, c) for i in ITEMS for c in INDUSTRIES]
    assert df.columns.names == ["item", "industry"]
    assert df.index.equals(pd.period_range("2009Q1", "2009Q3", freq="Q"))
    assert df.dtypes.eq(float).all()
    # はん用機械は2009年4〜6月期から
    assert np.isnan(df.loc[pd.Period("2009Q1", "Q"), ("040", "154")])
    assert not df.loc[pd.Period("2009Q2", "Q"):, ("040", "154")].isna().any()
    # ソフトウェアを含む値は、除く値より大きい
    assert (df["040"].fillna(0) >= df["225"].fillna(0)).all().all()


def test_error_status_is_rejected(tmp_path, source):
    data = fixture_data()
    data["GET_STATS_DATA"]["RESULT"].update({"STATUS": 1, "ERROR_MSG": "該当データはありません"})
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="正常に終了した応答でない：1"):
        source.load("capex")


def test_partial_response_is_rejected(tmp_path, source):
    data = fixture_data()
    data["GET_STATS_DATA"]["STATISTICAL_DATA"]["RESULT_INF"]["NEXT_KEY"] = 11
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="途中までしか取れていない"):
        source.load("capex")


def test_other_table_is_rejected(tmp_path, source):
    data = fixture_data()
    data["GET_STATS_DATA"]["STATISTICAL_DATA"]["TABLE_INF"]["TITLE"]["$"] = "時系列データ 季節調整"
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="表が宣言と食い違う"):
        source.load("capex")


def test_other_industry_name_is_rejected(tmp_path, source):
    data = fixture_data()
    for c in data["GET_STATS_DATA"]["STATISTICAL_DATA"]["CLASS_INF"]["CLASS_OBJ"]:
        if c["@id"] == "cat02":
            c["CLASS"][0]["@name"] = "医薬品製造業"
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="業種が宣言と食い違う"):
        source.load("capex")


def test_missing_column_is_rejected(tmp_path, source):
    data = fixture_data()
    data["GET_STATS_DATA"]["STATISTICAL_DATA"]["DATA_INF"]["VALUE"] = [
        v for v in values(data) if v["@cat02"] != "142"
    ]
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="値のない"):
        source.load("capex")


def test_other_unit_is_rejected(tmp_path, source):
    data = fixture_data()
    values(data)[0]["@unit"] = "億円"
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="規模か単位"):
        source.load("capex")


def test_non_numeric_value_is_rejected(tmp_path, source):
    data = fixture_data()
    values(data)[0]["$"] = "*"
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="値「\\*」が数値でない"):
        source.load("capex")


def test_gap_in_periods_is_rejected(tmp_path, source):
    data = fixture_data()
    data["GET_STATS_DATA"]["STATISTICAL_DATA"]["DATA_INF"]["VALUE"] = [
        v for v in values(data) if not (v["@cat02"] == "115" and v["@cat01"] == "040" and v["@time"] == "20092")
    ]
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="期間が途切れている\\(2009Q2 がない\\)"):
        source.load("capex")


def test_duplicated_value_is_rejected(tmp_path, source):
    data = fixture_data()
    values(data).append(dict(values(data)[0]))
    place(tmp_path, data)
    with pytest.raises(EstatHojinFormatError, match="重なっている"):
        source.load("capex")
