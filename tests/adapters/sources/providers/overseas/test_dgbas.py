"""行政院主計総処の取得先(adapters/sources/providers/overseas/dgbas.py)のテスト。

見本の Excel はテストの中で作る。見出しの9行・1982Q1〜1983Q4 の値・注記の行は、実際のファイル
(webdata2008saar(060a).xlsx の「GDP(Chained (2021) Dollars)SA」、左の4列)から写した。実際のファイルでは
最後の実績の期に「(p)」、その前に「(r)」、その後の見通しに「(f)」が付く。ここでは、写した8期の最後の
3期にそれぞれ「(r)」「(p)」「(f)」を付けて、その形を表す。
"""

import io

import openpyxl
import pandas as pd
import pytest

from adapters.sources.providers.overseas.dgbas import SHEET, URL, VERSION, DgbasFormatError, DgbasSource

HEADER = [
    ["經季節調整之國內生產毛額依支出分（連鎖實質值，以110年為參考年）", None, None, None],
    ["GDP by Expenditures, Seasonally Adjusted(Chained (2021) Dollars)", None, None, None],
    ["單位：新台幣百萬元 (Unit: Million NT$)", None, None, None],
    ["民國年/季", None, "Year/\nQuarter", "GDP"],
    *[[None] * 4] * 5,
]
BODY = [
    ["71年", "第1季", "1982Q1", 670633],
    [None, "第2季", "1982Q2", 664218],
    [None, "第3季", "1982Q3", 673454],
    [None, "第4季", "1982Q4", 683506],
    ["72年", "第1季", "1983Q1", 700651],
    [None, "第2季(r)", "1983Q2(r)", 716423],
    [None, "第3季(p)", "1983Q3(p)", 749898],
    [None, "第4季(f)", "1983Q4(f)", 767748],
]
FOOTER = [
    [None] * 4,
    ["說明：以2021年為參考年計算之連鎖實質值不具可加性。", None, None, None],
    ["Note: The chained-dollar (reference year=2021) estimates are not additive.", None, None, None],
]


def workbook(rows: list[list], sheet: str = SHEET) -> bytes:
    book = openpyxl.Workbook()
    book.active.title = "說明"
    ws = book.create_sheet(sheet)
    for row in rows:
        ws.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def rows(**changes) -> list[list]:
    """見本の行。changes は (行の番号 → 置き換える行)。番号は HEADER・BODY・FOOTER を通したもの。"""
    result = [list(r) for r in HEADER + BODY + FOOTER]
    for index, row in changes.items():
        result[int(index.removeprefix("r"))] = row
    return result


@pytest.fixture
def source(tmp_path):
    (tmp_path / "dgbas").mkdir()
    return DgbasSource(tmp_path)


def place(tmp_path, content: bytes) -> None:
    (tmp_path / "dgbas" / f"webdata2008saar({VERSION}).xlsx").write_bytes(content)


def test_item_declares_version():
    item = DgbasSource.items["gdp"]
    assert set(DgbasSource.items) == {"gdp"}
    assert item.version == "060a" and "(060a)" in item.url and item.url == URL
    assert item.file == "webdata2008saar(060a).xlsx"


def test_load_returns_actuals_without_forecasts(tmp_path, source):
    place(tmp_path, workbook(rows()))
    df = source.load("gdp")
    assert list(df.columns) == ["GDP"]
    # 改定値(r)と速報値(p)は実績として残し、見通し(f)は除く
    assert df.index.equals(pd.period_range("1982Q1", "1983Q3", freq="Q"))
    assert df.loc[pd.Period("1982Q1", "Q"), "GDP"] == 670633
    assert df.loc[pd.Period("1983Q3", "Q"), "GDP"] == 749898
    assert df.dtypes.eq(float).all()


def test_missing_sheet_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(), sheet="nominalGDP(at current prices)SA"))
    with pytest.raises(DgbasFormatError, match="シート"):
        source.load("gdp")


def test_other_title_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(r1=["GDP by Expenditures(at Current prices)", None, None, None])))
    with pytest.raises(DgbasFormatError, match="季節調整済みの実質GDPでない"):
        source.load("gdp")


def test_other_unit_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(r2=["單位：％ (Unit: ％)", None, None, None])))
    with pytest.raises(DgbasFormatError, match="百万台湾ドルでない"):
        source.load("gdp")


def test_moved_column_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(r3=["民國年/季", None, "Year/\nQuarter", "國內需求"])))
    with pytest.raises(DgbasFormatError, match="見出しが GDP でない"):
        source.load("gdp")


def test_gap_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(r11=[None, "第3季", "1982Q4", 673454])))
    with pytest.raises(DgbasFormatError, match="1982Q3 の行で 1982Q4 になっている"):
        source.load("gdp")


def test_actual_after_forecast_is_rejected(tmp_path, source):
    place(
        tmp_path,
        workbook(rows(r15=[None, "第3季(f)", "1983Q3(f)", 749898], r16=[None, "第4季", "1983Q4", 767748])),
    )
    with pytest.raises(DgbasFormatError, match="見通しの 1983Q3 の後に、実績の 1983Q4"):
        source.load("gdp")


def test_unreadable_period_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(r10=[None, "第2季", "1982-2", 664218])))
    with pytest.raises(DgbasFormatError, match="期間の欄「1982-2」が読めない"):
        source.load("gdp")


def test_non_numeric_value_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(r10=[None, "第2季", "1982Q2", "--"])))
    with pytest.raises(DgbasFormatError, match="1982Q2 の値「--」が数値でない"):
        source.load("gdp")
