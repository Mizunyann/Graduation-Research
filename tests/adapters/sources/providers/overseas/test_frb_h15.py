"""H.15 の取得先(adapters/sources/providers/overseas/frb_h15.py)のテスト。

見本は実際の CSV の見出しと、最初の4日・祝日(ND)の前後・最後の3日を切り出したもの(11系列のまま)。
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adapters.sources.providers.overseas.frb_h15 import PARAMS, URL, FrbH15FormatError, FrbH15Source

FIXTURE = Path(__file__).parents[4] / "fixtures" / "frb_h15" / "H15.csv"
CODE = "RIFLGFCY10_N.B"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "frb_h15").mkdir()
    return FrbH15Source(tmp_path)


def place(tmp_path, text: str) -> None:
    (tmp_path / "frb_h15" / "H15.csv").write_bytes(text.encode("utf-8"))


def fixture_text() -> str:
    return FIXTURE.read_bytes().decode("utf-8")


def day(text: str) -> pd.Period:
    return pd.Period(text, "D")


def test_item_declares_query():
    assert set(FrbH15Source.items) == {"ust10y"}
    item = FrbH15Source.items["ust10y"]
    assert item.file == "H15.csv" and item.url == URL and item.version is None
    assert item.params == PARAMS and item.params["rel"] == "H15"


def test_load_returns_ten_year_yield(tmp_path, source):
    place(tmp_path, fixture_text())
    df = source.load("ust10y")
    assert list(df.columns) == [CODE]
    assert df.index.freqstr == "D" and len(df) == 10
    assert df.loc[day("1962-01-02"), CODE] == 4.06
    assert df.loc[day("2026-11-12"), CODE] == 5.10
    assert df.dtypes.eq(float).all()


def test_no_data_is_missing(tmp_path, source):
    place(tmp_path, fixture_text())
    df = source.load("ust10y")
    assert np.isnan(df.loc[day("1962-02-12"), CODE])
    assert np.isnan(df.loc[day("2026-11-11"), CODE])
    assert df[CODE].isna().sum() == 2


def test_broken_header_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace('"Multiplier:"', '"Scale:"', 1))
    with pytest.raises(FrbH15FormatError, match="見出し"):
        source.load("ust10y")


def test_missing_series_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace(f'"{CODE}"', '"RIFLGFCY09_N.B"', 1))
    with pytest.raises(FrbH15FormatError, match=f"系列 {CODE}"):
        source.load("ust10y")


def test_other_unit_is_rejected(tmp_path, source):
    lines = fixture_text().split("\r\n")
    fields = lines[1].split(",")
    fields[9] = '"Basis_Points"'
    lines[1] = ",".join(fields)
    place(tmp_path, "\r\n".join(lines))
    with pytest.raises(FrbH15FormatError, match="宣言と食い違う"):
        source.load("ust10y")


def test_unsorted_dates_are_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("1962-02-09,", "1962-01-04,", 1))
    with pytest.raises(FrbH15FormatError, match="古い順に並んでいない"):
        source.load("ust10y")


def test_other_first_date_is_rejected(tmp_path, source):
    lines = fixture_text().split("\r\n")
    place(tmp_path, "\r\n".join(lines[:6] + lines[7:]))
    with pytest.raises(FrbH15FormatError, match="最初の日が 1962-01-02 でない"):
        source.load("ust10y")


def test_unreadable_date_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("1962-02-09,", "1962/02/09,", 1))
    with pytest.raises(FrbH15FormatError, match="日付「1962/02/09」が読めない"):
        source.load("ust10y")


def test_empty_value_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("1962-01-03,,,,3.24,,3.70,3.87,,4.03,", "1962-01-03,,,,3.24,,3.70,3.87,,,", 1))
    with pytest.raises(FrbH15FormatError, match="1962-01-03 の RIFLGFCY10_N.B の値「」"):
        source.load("ust10y")
