"""国民経済計算の年次推計の取得先(adapters/sources/providers/cao/esri_annual.py)のテスト。

実際のファイル(31シート、248KB)は大きいため、見本の Excel はテストの中で作る。見出しと2つの行の値は、
実際のファイル(2024s22n_jp.xlsx の「平成６」「平成７」、A〜I列)から写した。見本は1994・1995年の2年分
しかないため、版の最後の年(2024年)を確かめるテスト以外では、最後の年を1995年に差し替えて読む。
"""

import io

import openpyxl
import pandas as pd
import pytest

from adapters.sources.providers.cao import esri_annual
from adapters.sources.providers.cao.esri_annual import URL, EsriAnnualFormatError, EsriAnnualSource

VALUES = {
    1994: (
        ["　　　（１）研究・開発", 13398.3, 10284.3, 10056.5, 227.8, 1, 1, 0, 2001.2],
        [" 総固定資本形成合計", 168322.5, 90278.8, 77458.7, 12820.1, 1620, 1547.6, 72.4, 33004.5],
    ),
    1995: (
        ["　　　（１）研究・開発", 13745.8, 10481.1, 10252.2, 228.9, 1, 1, 0, 2115.2],
        [" 総固定資本形成合計", 169697.5, 93579.2, 80439.7, 13139.4, 1664, 1598, 66, 32689.6],
    ),
}
ERA = {1994: "平成６", 1995: "平成７"}


def sheet_rows(year: int, **changes) -> list[list]:
    """1年分のシートの行。changes は (行の番号 → 置き換える行)。"""
    rd, total = VALUES[year]
    rows = [
        ["22．固定資本マトリックス（名目）"],
        [],
        [],
        [],
        [f"（単位：１０億円）　　{ERA[year]}暦年（{year}）"],
        [None, "一国計", "　制度部門別"],
        [None, None, "　非金融法人企業", None, None, "　金融機関", None, None, "　一般政府"],
        ["資産分類＼制度部門別・経済活動別分類\n　　\n", None, None, "民間", "公的", None, "民間", "公的", None],
        *[[] for _ in range(12)],
        rd,
        [],
        [],
        [],
        total,
    ]
    for index, row in changes.items():
        rows[int(index.removeprefix("r"))] = row
    return rows


def workbook(sheets: dict[str, list[list]]) -> bytes:
    book = openpyxl.Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        ws = book.create_sheet(name)
        for row in rows:
            ws.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def two_years(**changes_1995) -> bytes:
    return workbook({"平成６": sheet_rows(1994), "平成７": sheet_rows(1995, **changes_1995)})


@pytest.fixture
def source(tmp_path):
    (tmp_path / "esri_annual").mkdir()
    return EsriAnnualSource(tmp_path)


@pytest.fixture
def until_1995(monkeypatch):
    monkeypatch.setattr(esri_annual, "LAST", pd.Period("1995", "Y"))


def place(tmp_path, content: bytes) -> None:
    (tmp_path / "esri_annual" / "2024s22n_jp.xlsx").write_bytes(content)


def test_item_declares_version():
    item = EsriAnnualSource.items["fixed_capital_matrix"]
    assert set(EsriAnnualSource.items) == {"fixed_capital_matrix"}
    assert item.file == "2024s22n_jp.xlsx" and item.url == URL and item.version == "2024年度年次推計"


def test_load_returns_public_sectors(tmp_path, source, until_1995):
    place(tmp_path, two_years())
    df = source.load("fixed_capital_matrix")
    assert df.index.equals(pd.period_range("1994", "1995", freq="Y"))
    assert list(df.columns) == [
        (asset, sector)
        for asset in ("研究・開発", "総固定資本形成合計")
        for sector in ("公的非金融企業", "公的金融機関", "一般政府")
    ]
    assert df.loc[pd.Period("1994", "Y"), ("研究・開発", "一般政府")] == 2001.2
    assert df.loc[pd.Period("1995", "Y"), ("研究・開発", "公的非金融企業")] == 228.9
    assert df.loc[pd.Period("1995", "Y"), ("総固定資本形成合計", "公的金融機関")] == 66
    assert df.dtypes.eq(float).all()


def test_other_version_is_rejected(tmp_path, source):
    place(tmp_path, two_years())
    with pytest.raises(EsriAnnualFormatError, match="最後の年が 1995 で、版"):
        source.load("fixed_capital_matrix")


def test_other_title_is_rejected(tmp_path, source, until_1995):
    place(tmp_path, two_years(r0=["21．固定資本マトリックス（実質）"]))
    with pytest.raises(EsriAnnualFormatError, match="平成７」 の表の名前"):
        source.load("fixed_capital_matrix")


def test_other_unit_is_rejected(tmp_path, source, until_1995):
    place(tmp_path, two_years(r4=["（単位：兆円）　　平成７暦年（1995）"]))
    with pytest.raises(EsriAnnualFormatError, match="単位と年の欄"):
        source.load("fixed_capital_matrix")


def test_gap_in_years_is_rejected(tmp_path, source, until_1995):
    place(tmp_path, two_years(r4=["（単位：１０億円）　　平成８暦年（1996）"]))
    with pytest.raises(EsriAnnualFormatError, match="年が 1996 で、1995 でない"):
        source.load("fixed_capital_matrix")


def test_moved_column_is_rejected(tmp_path, source, until_1995):
    header = ["資産分類", None, None, "民間", "民間", None, "民間", "公的", None]
    place(tmp_path, two_years(r7=header))
    with pytest.raises(EsriAnnualFormatError, match="5 列目が公的非金融企業の列でない"):
        source.load("fixed_capital_matrix")


def test_missing_row_is_rejected(tmp_path, source, until_1995):
    place(tmp_path, two_years(r20=["（１）研究開発", 1, 1, 1, 1, 1, 1, 1, 1]))
    with pytest.raises(EsriAnnualFormatError, match="（１）研究・開発」の行が1つだけある形でない"):
        source.load("fixed_capital_matrix")


def test_non_numeric_value_is_rejected(tmp_path, source, until_1995):
    rd = list(VALUES[1995][0])
    rd[8] = "…"
    place(tmp_path, two_years(r20=rd))
    with pytest.raises(EsriAnnualFormatError, match="1995 の研究・開発\\(一般政府\\)の値「…」"):
        source.load("fixed_capital_matrix")
