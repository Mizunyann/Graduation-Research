"""Eurostat の取得先(adapters/sources/providers/overseas/eurostat.py)のテスト。

見本は実際の CSV から、1995Q1〜1997Q4 の行を切り出したもの。
"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.overseas.eurostat import BASE_URL, PARAMS, EurostatFormatError, EurostatSource

FIXTURE = Path(__file__).parents[4] / "fixtures" / "eurostat" / "EU27.csv"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "eurostat").mkdir()
    return EurostatSource(tmp_path)


def fixture_text() -> str:
    return FIXTURE.read_bytes().decode("utf-8")


def place(tmp_path, text: str) -> None:
    (tmp_path / "eurostat" / "EU27.csv").write_bytes(text.encode("utf-8"))


def without_period(text: str, period: str) -> str:
    return "\r\n".join(l for l in text.split("\r\n") if f",{period}," not in l)


def test_item_declares_series():
    assert set(EurostatSource.items) == {"EU27", "DE", "FR", "FI", "SE"}
    assert EurostatSource.items["SE"].url == f"{BASE_URL}/Q.CLV20_MEUR.SCA.B1GQ.SE"
    item = EurostatSource.items["EU27"]
    assert item.file == "EU27.csv" and item.params == PARAMS and item.version is None
    assert item.url == f"{BASE_URL}/Q.CLV20_MEUR.SCA.B1GQ.EU27_2020"


def test_load_returns_eu27(tmp_path, source):
    place(tmp_path, fixture_text())
    df = source.load("EU27")
    assert list(df.columns) == ["EU27_2020"]
    assert df.index.equals(pd.period_range("1995Q1", "1997Q4", freq="Q"))
    assert df.loc[pd.Period("1995Q1", "Q"), "EU27_2020"] == 2360716.7
    assert df.dtypes.eq(float).all()


def test_missing_field_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace(",s_adj,", ",adj,", 1))
    with pytest.raises(EurostatFormatError, match="列 s_adj がない"):
        source.load("EU27")


@pytest.mark.parametrize(
    ("old", "new"),
    [(",SCA,", ",SA,"), (",CLV20_MEUR,", ",CLV25_MEUR,"), (",EU27_2020,", ",EU28,")],
)
def test_other_series_is_rejected(tmp_path, source, old, new):
    place(tmp_path, fixture_text().replace(old, new, 1))
    with pytest.raises(EurostatFormatError, match="宣言と食い違う系列"):
        source.load("EU27")


def test_gap_is_rejected(tmp_path, source):
    place(tmp_path, without_period(fixture_text(), "1996-Q2"))
    with pytest.raises(EurostatFormatError, match="1996Q1 の次が 1996Q3"):
        source.load("EU27")


def test_other_first_period_is_rejected(tmp_path, source):
    place(tmp_path, without_period(fixture_text(), "1995-Q1"))
    with pytest.raises(EurostatFormatError, match="最初の期が 1995Q2"):
        source.load("EU27")


def test_duplicated_period_is_rejected(tmp_path, source):
    line = next(l for l in fixture_text().split("\r\n") if ",1996-Q2," in l)
    place(tmp_path, fixture_text() + line + "\r\n")
    with pytest.raises(EurostatFormatError, match="1996Q2 が重なっている"):
        source.load("EU27")


def test_unreadable_period_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace(",1996-Q2,", ",1996-06,", 1))
    with pytest.raises(EurostatFormatError, match="期間「1996-06」が読めない"):
        source.load("EU27")


def test_empty_value_is_rejected(tmp_path, source):
    line = next(l for l in fixture_text().split("\r\n") if ",1996-Q2," in l)
    fields = line.split(",")
    fields[8] = ""
    place(tmp_path, fixture_text().replace(line, ",".join(fields), 1))
    with pytest.raises(EurostatFormatError, match="1996Q2 の値「」が数値でない"):
        source.load("EU27")
