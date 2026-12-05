"""一般会計税収実績の取得先(adapters/sources/providers/mof/mof_tax.py)のテスト。

xls を書く道具がないため、ファイルを読むテストは実際のファイル(tests/fixtures/mof_tax/zeisyu.xls、
2026年11月16日に取得、24KB)で行う。食い違いのテストは、シートの行を写した見本(1979〜1981年度の3年分)を
build に渡して行い、最初と最後の年度を見本に合わせて差し替える。
"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.base import Remote
from adapters.sources.providers.mof import mof_tax
from adapters.sources.providers.mof.mof_tax import URL, MofTaxFormatError, MofTaxSource, build

FIXTURE = Path(__file__).parents[4] / "fixtures" / "mof_tax" / "zeisyu.xls"


def rows(**changes) -> list[list]:
    """実際のファイルの1〜6行目と、1979〜1981年度の行を写した見本。changes は (行の番号 → 置き換える行)。"""
    table = [
        ["", "", "", "", "", "", "", ""],
        ["", "昭和54年度以降の税収の推移", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", "（億円）"],
        ["", "年度", "", "", "一般会計税収", "所得税収", "法人税収", "消費税収"],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "昭和", 54.0, 1979.0, 237295.0, 92720.0, 73859.0, "ー"],
        ["", "", 55.0, 1980.0, 268687.0, 107996.0, 89227.0, "ー"],
        ["", "", 56.0, 1981.0, 289521.0, 119804.0, 88225.0, "ー"],
    ]
    for index, row in changes.items():
        table[int(index.removeprefix("r"))] = row
    return table


@pytest.fixture
def until_1981(monkeypatch):
    monkeypatch.setattr(mof_tax, "LAST", pd.Period("1981", "Y"))


def test_item_declares_version():
    assert MofTaxSource.items == {"zeisyu": Remote(file="zeisyu.xls", url=URL, version="令和7年度決算まで")}


def test_load_reads_actual_file(tmp_path):
    (tmp_path / "mof_tax").mkdir()
    (tmp_path / "mof_tax" / "zeisyu.xls").write_bytes(FIXTURE.read_bytes())
    df = MofTaxSource(tmp_path).load("zeisyu")
    assert df.index.equals(pd.period_range("1979", "2025", freq="Y"))
    assert list(df.columns) == ["一般会計税収"]
    assert df.loc[pd.Period("1993", "Y"), "一般会計税収"] == 541262
    assert df.loc[pd.Period("2024", "Y"), "一般会計税収"] == 752321
    assert df.loc[pd.Period("2025", "Y"), "一般会計税収"] == 842226
    assert df.dtypes.eq(float).all()


def test_build_reads_rows(until_1981):
    df = build(rows(), "見本")
    assert df["一般会計税収"].tolist() == [237295.0, 268687.0, 289521.0]


def test_other_version_is_rejected():
    with pytest.raises(MofTaxFormatError, match="最後の年度が 1981 で、版\\(令和7年度決算まで\\)の 2025 でない"):
        build(rows(), "見本")


def test_other_first_year_is_rejected(until_1981):
    with pytest.raises(MofTaxFormatError, match="最初の年度が 1980 で、1979 でない"):
        build(rows(r6=["", "", "", "", "", "", "", ""]), "見本")


def test_other_title_is_rejected(until_1981):
    with pytest.raises(MofTaxFormatError, match="表の名前"):
        build(rows(r1=["", "平成元年度以降の税収の推移"]), "見本")


def test_other_unit_is_rejected(until_1981):
    with pytest.raises(MofTaxFormatError, match="単位"):
        build(rows(r2=["", "", "", "", "", "", "", "（兆円）"]), "見本")


def test_moved_column_is_rejected(until_1981):
    with pytest.raises(MofTaxFormatError, match="5 列目が「一般会計税収」でない"):
        build(rows(r3=["", "年度", "", "", "所得税収", "一般会計税収", "法人税収", "消費税収"]), "見本")


def test_gap_in_years_is_rejected(until_1981):
    with pytest.raises(MofTaxFormatError, match="年度が途切れている\\(1979 の次が 1981\\)"):
        build(rows(r7=["", "", "", "", "", "", "", ""]), "見本")


def test_unreadable_year_is_rejected(until_1981):
    with pytest.raises(MofTaxFormatError, match="年度「1980年度」が読めない"):
        build(rows(r7=["", "", 55.0, "1980年度", 268687.0, 107996.0, 89227.0, "ー"]), "見本")


def test_non_numeric_value_is_rejected(until_1981):
    with pytest.raises(MofTaxFormatError, match="1980 年度の一般会計税収「ー」が数値でない"):
        build(rows(r7=["", "", 55.0, 1980.0, "ー", 107996.0, 89227.0, "ー"]), "見本")
