"""四半期別GDP速報の取得先(adapters/sources/providers/cao/esri_qe.py)のテスト。

見本は実際の名目季節調整系列(gaku-mk)の CSV を、左から11列に切ったもの(期間はすべて残す)。
年度の表の見本は実際の名目年度(gaku-mfy)の CSV を、同じく左から11列に切ったもの。ただし、単位が27列目に
あるため、1行目だけは切らずに残す。
"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.cao.esri_qe import (
    BASE_URL,
    VERSION,
    EsriQeFormatError,
    EsriQeSource,
)

FIXTURE = Path(__file__).parents[4] / "fixtures" / "esri_qe" / "gaku-mk.csv"
FISCAL_FIXTURE = Path(__file__).parents[4] / "fixtures" / "esri_qe" / "gaku-mfy.csv"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "esri_qe").mkdir()
    return EsriQeSource(tmp_path)


def place(tmp_path, key: str, text: str) -> None:
    (tmp_path / "esri_qe" / f"{key}.csv").write_bytes(text.encode("cp932"))


def fixture_text() -> str:
    return FIXTURE.read_bytes().decode("cp932")


def as_real(text: str) -> str:
    """見本の表の名前と単位を、実質季節調整系列(gaku-jk)のものに替える。"""
    return text.replace("名目季節調整系列", "実質季節調整系列", 1).replace(
        "(単位:10億円)", "(単位:2020暦年連鎖価格、10億円)", 1
    )


def without_quarter(text: str, period: str) -> str:
    """見本から1つの四半期の行を除く。期間の行は見出しの7行の下に1994Q1から並ぶ。"""
    lines = text.split("\r\n")
    del lines[7 + (pd.Period(period, "Q") - pd.Period("1994Q1", "Q")).n]
    return "\r\n".join(lines)


def test_items_are_one_per_csv():
    assert set(EsriQeSource.items) == {"gaku-jk", "gaku-mk", "def-qk", "gaku-mfy"}
    item = EsriQeSource.items["gaku-jk"]
    assert item.file == "gaku-jk.csv"
    assert item.url == f"{BASE_URL}/gaku-jk2622.csv"
    assert "/qe262_2/" in item.url
    assert item.version == VERSION and item.params == {}


def test_load_returns_declared_columns_for_all_quarters(tmp_path, source):
    place(tmp_path, "gaku-mk", fixture_text())
    df = source.load("gaku-mk")
    assert list(df.columns) == ["GDP", "PublicInvestment"]
    assert df.index.equals(pd.period_range("1994Q1", "2026Q2", freq="Q"))
    assert df.loc[pd.Period("1994Q1", "Q"), "GDP"] == 521932.3
    assert df.loc[pd.Period("2026Q2", "Q"), "PublicInvestment"] == 33930.5
    assert df.dtypes.eq(float).all()


def test_load_returns_only_declared_columns(tmp_path, source):
    place(tmp_path, "gaku-jk", as_real(fixture_text()))
    df = source.load("gaku-jk")
    assert list(df.columns) == ["GDP"]


def test_other_table_is_rejected(tmp_path, source):
    # 名目の CSV を実質の key に置いた場合
    place(tmp_path, "gaku-jk", fixture_text())
    with pytest.raises(EsriQeFormatError, match="表の名前か単位"):
        source.load("gaku-jk")


def test_other_unit_is_rejected(tmp_path, source):
    place(tmp_path, "gaku-mk", fixture_text().replace("(単位:10億円)", "(単位:兆円)", 1))
    with pytest.raises(EsriQeFormatError, match="表の名前か単位"):
        source.load("gaku-mk")


def test_moved_column_is_rejected(tmp_path, source):
    text = fixture_text().replace(",PublicInvestment,", ",PublicInventories,", 1)
    place(tmp_path, "gaku-mk", text)
    with pytest.raises(EsriQeFormatError, match="10 列目が 公的固定資本形成"):
        source.load("gaku-mk")


def test_gap_in_periods_is_rejected(tmp_path, source):
    place(tmp_path, "gaku-mk", without_quarter(fixture_text(), "2000Q2"))
    with pytest.raises(EsriQeFormatError, match="2000Q1 の次の行が 2000Q2 でない。期間の欄は「7- 9.」"):
        source.load("gaku-mk")


def test_gap_at_row_with_year_is_rejected(tmp_path, source):
    # 年の書かれた行(2000/ 1- 3.)が抜けても、続く行を1999年のものと読まない
    place(tmp_path, "gaku-mk", without_quarter(fixture_text(), "2000Q1"))
    with pytest.raises(EsriQeFormatError, match="1999Q4 の次の行が 2000Q1 でない。期間の欄は「4- 6.」"):
        source.load("gaku-mk")


def test_year_on_other_quarter_is_rejected(tmp_path, source):
    text = fixture_text().replace('\r\n4- 6.,"519,859.4 "', '\r\n1994/ 4- 6.,"519,859.4 "', 1)
    place(tmp_path, "gaku-mk", text)
    with pytest.raises(EsriQeFormatError, match="1994Q1 の次の行が 1994Q2 でない。期間の欄は「1994/ 4- 6.」"):
        source.load("gaku-mk")


def test_other_version_is_rejected(tmp_path, source):
    # 最後の四半期(2026年4-6月期)の行がない
    text = fixture_text().replace('4- 6.,"689,219.1 "', "＊", 1)
    place(tmp_path, "gaku-mk", text)
    with pytest.raises(EsriQeFormatError, match=r"1994Q1〜2026Q1\)が版"):
        source.load("gaku-mk")


def test_non_numeric_value_is_rejected(tmp_path, source):
    place(tmp_path, "gaku-mk", fixture_text().replace('"46,425.4 "', "***", 1))
    with pytest.raises(EsriQeFormatError, match="1994Q1 の PublicInvestment の値「\\*\\*\\*」"):
        source.load("gaku-mk")


def test_missing_body_is_rejected(tmp_path, source):
    place(tmp_path, "gaku-mk", "\r\n".join(fixture_text().split("\r\n")[:7]))
    with pytest.raises(EsriQeFormatError, match="本体がない"):
        source.load("gaku-mk")


# ---------------------------------------------------------------------------
# 年度の表(gaku-mfy)
# ---------------------------------------------------------------------------


def fiscal_text() -> str:
    return FISCAL_FIXTURE.read_bytes().decode("cp932")


def without_fiscal_year(text: str, year: int) -> str:
    """年度の表の見本から1つの年度の行を除く。年度の行は見出しの7行の下に1994年度から並ぶ。"""
    lines = text.split("\r\n")
    del lines[7 + year - 1994]
    return "\r\n".join(lines)


def test_fiscal_year_table_is_declared():
    item = EsriQeSource.items["gaku-mfy"]
    assert item.file == "gaku-mfy.csv"
    assert item.url == f"{BASE_URL}/gaku-mfy2622.csv"


def test_load_returns_fiscal_years(tmp_path, source):
    place(tmp_path, "gaku-mfy", fiscal_text())
    df = source.load("gaku-mfy")
    assert list(df.columns) == ["GDP"]
    assert df.index.equals(pd.period_range("1994", "2025", freq="Y"))
    assert df.loc[pd.Period("1994", "Y"), "GDP"] == 522040.3
    assert df.loc[pd.Period("2025", "Y"), "GDP"] == 672669.5
    assert df.dtypes.eq(float).all()


def test_quarterly_table_under_fiscal_key_is_rejected(tmp_path, source):
    place(tmp_path, "gaku-mfy", fixture_text())
    with pytest.raises(EsriQeFormatError, match="表の名前か単位"):
        source.load("gaku-mfy")


def test_gap_in_fiscal_years_is_rejected(tmp_path, source):
    place(tmp_path, "gaku-mfy", without_fiscal_year(fiscal_text(), 2000))
    with pytest.raises(EsriQeFormatError, match="1999 の次の行が 2001"):
        source.load("gaku-mfy")


def test_unreadable_fiscal_year_is_rejected(tmp_path, source):
    place(tmp_path, "gaku-mfy", fiscal_text().replace("\r\n1995/4-3.,", "\r\n1995/1-12.,", 1))
    with pytest.raises(EsriQeFormatError, match="期間の欄「1995/1-12.」が読めない"):
        source.load("gaku-mfy")


def test_other_fiscal_version_is_rejected(tmp_path, source):
    # 最後の年度(2025年度)の行がない
    place(tmp_path, "gaku-mfy", without_fiscal_year(fiscal_text(), 2025))
    with pytest.raises(EsriQeFormatError, match=r"1994〜2024\)が版"):
        source.load("gaku-mfy")
