"""OECD の取得先(adapters/sources/providers/overseas/oecd_qna.py)のテスト。

見本は実際の CSV から、英国は1994Q1〜1996Q4、中国は2009Q1〜2012Q4 の行を切り出したもの
(行の並びは元のまま。期間の順になっていない)。
"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.overseas.oecd_qna import (
    BASE_URL,
    PARAMS,
    QUERIES,
    OecdQnaFormatError,
    OecdQnaSource,
)

FIXTURES = Path(__file__).parents[4] / "fixtures" / "oecd_qna"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "oecd_qna").mkdir()
    return OecdQnaSource(tmp_path)


def fixture_text(key: str) -> str:
    return (FIXTURES / f"{key}.csv").read_bytes().decode("utf-8")


def place(tmp_path, key: str, text: str) -> None:
    (tmp_path / "oecd_qna" / f"{key}.csv").write_bytes(text.encode("utf-8"))


def without_period(text: str, period: str, transformation: str = "LA") -> str:
    lines = text.split("\r\n")
    return "\r\n".join(l for l in lines if f",{transformation},T0102,{period}," not in l)


def quarter(text: str) -> pd.Period:
    return pd.Period(text, "Q")


def test_items_are_one_per_country():
    assert set(OecdQnaSource.items) == {"USA", "GBR", "KOR", "IDN", "CHN"}
    item = OecdQnaSource.items["GBR"]
    assert item.file == "GBR.csv" and item.params == PARAMS and item.version is None
    assert item.url == f"{BASE_URL}/Q.Y.GBR.S1.S1.B1GQ._Z._Z._Z.XDC.LR.LA.T0102"
    assert OecdQnaSource.items["CHN"].url.endswith("/Q.Y.CHN.S1.S1.B1GQ._Z._Z._Z.PC.L.GY+G1.T0102")
    # 系列のキーは13の項目をすべて書く
    assert all(len(QUERIES[a].key(a).split(".")) == 13 for a in QUERIES)


def test_level_is_sorted_by_period(tmp_path, source):
    place(tmp_path, "GBR", fixture_text("GBR"))
    df = source.load("GBR")
    assert list(df.columns) == ["LA"]
    assert df.index.equals(pd.period_range("1994Q1", "1996Q4", freq="Q"))
    assert df.loc[quarter("1996Q2"), "LA"] == 1443703.2
    assert df.dtypes.eq(float).all()


def test_china_returns_two_growth_rates(tmp_path, source):
    place(tmp_path, "CHN", fixture_text("CHN"))
    df = source.load("CHN")
    assert list(df.columns) == ["GY", "G1"]
    assert df.index.equals(pd.period_range("2009Q1", "2012Q4", freq="Q"))
    # 前期比(G1)は2011Q1から
    assert df.loc[:"2010Q4", "G1"].isna().all()
    assert not df.loc["2011Q1":, "G1"].isna().any()
    assert not df["GY"].isna().any()


def test_missing_field_is_rejected(tmp_path, source):
    place(tmp_path, "GBR", fixture_text("GBR").replace("UNIT_MULT", "MULT", 1))
    with pytest.raises(OecdQnaFormatError, match="列 UNIT_MULT がない"):
        source.load("GBR")


def test_other_series_is_rejected(tmp_path, source):
    # 季節調整なし(N)の行が混ざった場合
    place(tmp_path, "GBR", fixture_text("GBR").replace(",Q,Y,GBR,", ",Q,N,GBR,", 1))
    with pytest.raises(OecdQnaFormatError, match="宣言と食い違う系列 Q.N.GBR"):
        source.load("GBR")


def test_other_country_is_rejected(tmp_path, source):
    place(tmp_path, "USA", fixture_text("GBR"))
    with pytest.raises(OecdQnaFormatError, match="宣言と食い違う系列 Q.Y.GBR"):
        source.load("USA")


def test_other_unit_mult_is_rejected(tmp_path, source):
    place(tmp_path, "GBR", fixture_text("GBR").replace(",6,GBP", ",3,GBP", 1))
    with pytest.raises(OecdQnaFormatError, match="単位の倍率が 3"):
        source.load("GBR")


def test_other_reference_year_is_rejected(tmp_path, source):
    place(tmp_path, "GBR", fixture_text("GBR").replace(",2020,,F,", ",2015,,F,", 1))
    with pytest.raises(OecdQnaFormatError, match="基準年が 2015"):
        source.load("GBR")


def test_missing_series_is_rejected(tmp_path, source):
    lines = [l for l in fixture_text("CHN").split("\r\n") if ",G1," not in l]
    place(tmp_path, "CHN", "\r\n".join(lines))
    with pytest.raises(OecdQnaFormatError, match="G1 の値がない"):
        source.load("CHN")


def test_gap_is_rejected(tmp_path, source):
    place(tmp_path, "GBR", without_period(fixture_text("GBR"), "1995-Q2"))
    with pytest.raises(OecdQnaFormatError, match="1995Q1 の次が 1995Q3"):
        source.load("GBR")


def test_duplicated_period_is_rejected(tmp_path, source):
    text = fixture_text("GBR")
    line = next(l for l in text.split("\r\n") if ",1995-Q2," in l)
    place(tmp_path, "GBR", text.rstrip("\r\n") + "\r\n" + line + "\r\n")
    with pytest.raises(OecdQnaFormatError, match="1995Q2 が重なっている"):
        source.load("GBR")


def test_unreadable_period_is_rejected(tmp_path, source):
    place(tmp_path, "GBR", fixture_text("GBR").replace(",1995-Q2,", ",1995-06,", 1))
    with pytest.raises(OecdQnaFormatError, match="期間「1995-06」が読めない"):
        source.load("GBR")


def test_empty_value_is_rejected(tmp_path, source):
    line = next(l for l in fixture_text("GBR").split("\r\n") if ",1995-Q2," in l)
    fields = line.split(",")
    fields[15] = ""
    place(tmp_path, "GBR", fixture_text("GBR").replace(line, ",".join(fields), 1))
    with pytest.raises(OecdQnaFormatError, match="1995Q2 の値「」が数値でない"):
        source.load("GBR")

