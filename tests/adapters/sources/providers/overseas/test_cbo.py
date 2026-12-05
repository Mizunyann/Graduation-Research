"""CBO の取得先(adapters/sources/providers/overseas/cbo.py)のテスト。

実際のファイル(1.5MB)は大きいため、見本の Excel はテストの中で作る。1行目・5行目・7行目の見出しと
金利の3行は、実際のファイル(51135-2026-02-Economic-Projections.xlsx の「1. Quarterly」、2023Q1〜2024Q1)から写した。
"""

import io

import openpyxl
import pandas as pd
import pytest

from adapters.sources.base import FetchError, Manual
from adapters.sources.providers.overseas.cbo import FILE, PAGE_URL, SHEET, CboFormatError, CboSource

EDITION = (
    "This file presents data that supplement CBO's February 2026 report "
    "The Budget and Economic Outlook: 2026 to 2036."
)
TEN_YEAR = ["10-Year Treasury note", "Percent", 3.646, 3.593, 4.15, 4.44, 4.16]


def rows(edition=EDITION, header=None, ten_year=None, extra=()) -> list[list]:
    return [
        [edition],
        ["www.cbo.gov/publication/61882"],
        [],
        [],
        ["1. February 2026 Baseline Forecast—Data Release (Quarterly)"],
        [],
        header or [None, "Units", "2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"],
        ["Output"],
        [],
        ["Interest rates"],
        ten_year or TEN_YEAR,
        ["3-Month Treasury bill", "Percent", 4.626, 5.073, 5.29, 5.283, 5.233],
        ["Federal funds rate", "Percent", 4.516, 4.99, 5.26, 5.33, 5.33],
        *extra,
    ]


def workbook(content: list[list], sheet: str = SHEET) -> bytes:
    book = openpyxl.Workbook()
    book.active.title = "Contents"
    ws = book.create_sheet(sheet)
    for row in content:
        ws.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def source(tmp_path):
    (tmp_path / "cbo").mkdir()
    return CboSource(tmp_path)


def place(tmp_path, content: bytes) -> None:
    (tmp_path / "cbo" / FILE).write_bytes(content)


def test_item_is_manual():
    item = CboSource.items["projections"]
    assert set(CboSource.items) == {"projections"}
    assert isinstance(item, Manual)
    assert item.file == FILE and item.url == PAGE_URL and item.version == "2026年2月"


def test_fetch_without_file_shows_url(tmp_path):
    def never(url, params):
        raise AssertionError("手で置くものはネットから取らない")

    with pytest.raises(FetchError, match="recurring-data/51135"):
        CboSource(tmp_path, downloader=never).fetch()


def test_load_returns_ten_year_yield(tmp_path, source):
    place(tmp_path, workbook(rows()))
    df = source.load("projections")
    assert list(df.columns) == ["10-Year Treasury note"]
    assert df.index.equals(pd.period_range("2023Q1", "2024Q1", freq="Q"))
    assert df.loc[pd.Period("2023Q1", "Q"), "10-Year Treasury note"] == 3.646
    assert df.dtypes.eq(float).all()


def test_missing_sheet_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(), sheet="2. Calendar Year"))
    with pytest.raises(CboFormatError, match="シート"):
        source.load("projections")


def test_other_edition_is_rejected(tmp_path, source):
    edition = EDITION.replace("February 2026", "January 2027").replace("2026 to 2036", "2027 to 2037")
    place(tmp_path, workbook(rows(edition=edition)))
    with pytest.raises(CboFormatError, match="2026年2月の版でない"):
        source.load("projections")


def test_missing_header_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(header=[None, "Unit", "2023Q1"])))
    with pytest.raises(CboFormatError, match="列の見出し"):
        source.load("projections")


def test_gap_in_quarters_is_rejected(tmp_path, source):
    header = [None, "Units", "2023Q1", "2023Q2", "2023Q4", "2024Q1", "2024Q2"]
    place(tmp_path, workbook(rows(header=header)))
    with pytest.raises(CboFormatError, match="2023Q2 の次が 2023Q4"):
        source.load("projections")


def test_unreadable_quarter_is_rejected(tmp_path, source):
    header = [None, "Units", "2023Q1", "2023-2", "2023Q3", "2023Q4", "2024Q1"]
    place(tmp_path, workbook(rows(header=header)))
    with pytest.raises(CboFormatError, match="見出し「2023-2」が読めない"):
        source.load("projections")


def test_duplicated_series_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(extra=[TEN_YEAR])))
    with pytest.raises(CboFormatError, match="1つだけある形でない\\(2 行\\)"):
        source.load("projections")


def test_other_unit_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(ten_year=["10-Year Treasury note", "Basis points", 1, 2, 3, 4, 5])))
    with pytest.raises(CboFormatError, match="単位が「Basis points」"):
        source.load("projections")


def test_empty_value_is_rejected(tmp_path, source):
    place(tmp_path, workbook(rows(ten_year=["10-Year Treasury note", "Percent", 3.646, None, 4.15, 4.44, 4.16])))
    with pytest.raises(CboFormatError, match="2023Q2 の値「None」が数値でない"):
        source.load("projections")
