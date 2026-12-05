"""国債金利情報の取得先(adapters/sources/providers/mof/mof_jgb_rates.py)のテスト。

見本は実際の CSV から、最初の3日、昭和から平成への境目、平成から令和への境目の行を切り出したもの。
"""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adapters.sources.providers.mof.mof_jgb_rates import (
    URL,
    MofJgbRatesFormatError,
    MofJgbRatesSource,
    to_western,
)

FIXTURE = Path(__file__).parents[4] / "fixtures" / "mof_jgb_rates" / "jgbcm_all.csv"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "mof_jgb_rates").mkdir()
    return MofJgbRatesSource(tmp_path)


def place(tmp_path, text: str) -> None:
    (tmp_path / "mof_jgb_rates" / "jgbcm_all.csv").write_bytes(text.encode("cp932"))


def fixture_text() -> str:
    return FIXTURE.read_bytes().decode("cp932")


def day(text: str) -> pd.Period:
    return pd.Period(text, "D")


def test_item_declares_file():
    item = MofJgbRatesSource.items["jgbcm_all"]
    assert set(MofJgbRatesSource.items) == {"jgbcm_all"}
    assert item.file == "jgbcm_all.csv" and item.url == URL
    assert item.params == {} and item.version is None


def test_load_returns_declared_maturities(tmp_path, source):
    place(tmp_path, fixture_text())
    df = source.load("jgbcm_all")
    assert list(df.columns) == ["1年", "5年", "10年", "15年"]
    assert df.index.freqstr == "D" and len(df) == 12
    assert df.loc[day("1974-09-24"), "1年"] == 10.327
    assert df.loc[day("2019-04-26"), "10年"] == -0.045
    # 10年は1986年7月からで、それより前は「-」
    assert np.isnan(df.loc[day("1974-09-24"), "10年"])
    assert df.loc[day("1974-09-24"), "5年"] == 8.348
    assert np.isnan(df.loc[day("1974-09-24"), "15年"])
    assert df.dtypes.eq(float).all()


def test_era_boundaries_are_converted(tmp_path, source):
    place(tmp_path, fixture_text())
    index = source.load("jgbcm_all").index
    assert day("1989-01-06") in index and day("1989-01-09") in index  # S64.1.6, H1.1.9
    assert day("2019-04-26") in index and day("2019-05-07") in index  # H31.4.26, R1.5.7


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("S49.9.24", dt.date(1974, 9, 24)),
        ("S64.1.7", dt.date(1989, 1, 7)),
        ("H1.1.8", dt.date(1989, 1, 8)),
        ("H6.1.4", dt.date(1994, 1, 4)),
        ("H31.4.30", dt.date(2019, 4, 30)),
        ("R1.5.1", dt.date(2019, 5, 1)),
        ("R8.10.30", dt.date(2026, 10, 30)),
    ],
)
def test_japanese_date_is_converted(text, expected):
    assert to_western(text, "x") == expected


@pytest.mark.parametrize("text", ["S64.1.8", "H1.1.7", "H31.5.1", "R1.4.30"])
def test_date_outside_era_is_rejected(text):
    with pytest.raises(MofJgbRatesFormatError, match="元号の範囲から外れる"):
        to_western(text, "x")


@pytest.mark.parametrize("text", ["T15.1.1", "1994/1/4", "H6.13.1"])
def test_unreadable_date_is_rejected(text):
    with pytest.raises(MofJgbRatesFormatError, match="基準日"):
        to_western(text, "x")


def test_other_title_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("国債金利情報,", "国債金利情報 (令和8年11月),", 1))
    with pytest.raises(MofJgbRatesFormatError, match="表の名前か単位"):
        source.load("jgbcm_all")


def test_moved_column_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace(",9年,10年,", ",10年,9年,", 1))
    with pytest.raises(MofJgbRatesFormatError, match="11 列目が 10年 でない"):
        source.load("jgbcm_all")


def test_unsorted_dates_are_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("H1.1.10,", "S64.1.5,", 1))
    with pytest.raises(MofJgbRatesFormatError, match="古い順に並んでいない"):
        source.load("jgbcm_all")


def test_other_first_date_is_rejected(tmp_path, source):
    lines = fixture_text().split("\r\n")
    place(tmp_path, "\r\n".join(lines[:2] + lines[3:]))
    with pytest.raises(MofJgbRatesFormatError, match="最初の基準日が 1974-09-24 でない"):
        source.load("jgbcm_all")


def test_non_numeric_value_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("R1.5.8,-0.162,", "R1.5.8,*,", 1))
    with pytest.raises(MofJgbRatesFormatError, match="2019-05-08 の 1年 の値「\\*」"):
        source.load("jgbcm_all")


def test_missing_body_is_rejected(tmp_path, source):
    place(tmp_path, "\r\n".join(fixture_text().split("\r\n")[:2]))
    with pytest.raises(MofJgbRatesFormatError, match="本体がない"):
        source.load("jgbcm_all")
