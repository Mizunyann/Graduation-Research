"""中長期の経済財政に関する試算の取得先(adapters/sources/providers/cao/cao_shisan.py)のテスト。

見本の Excel はテストの中で作る。行の並び(B列のケースの見出し、A列の「年　　　度」の行と指標の行、
年度はD列から)は実際のファイル(keisuuhyo.xlsx の「計数表 (長期)」)に合わせ、年度は2038〜2040年度の
3つに縮めた。現状投影ケースの値は実際のファイルから写した。openpyxl は保存するときに更新日時を今の時刻に
するため、保存した後に docProps/core.xml の更新日時を書き換える。
"""

import io
import re
import zipfile

import openpyxl
import pandas as pd
import pytest

from adapters.sources.providers.cao.cao_shisan import URL, CaoShisanFormatError, CaoShisanSource

YEARS = [2038, 2039, 2040]
CURRENT = {"賃金上昇率": [2.2, 2.2, 2.2], "消費者物価上昇率": [2.0, 2.0, 2.0]}
GROWTH = {"賃金上昇率": [3.0, 3.0, 3.0], "消費者物価上昇率": [2.1, 2.1, 2.1]}
VERSION_STAMP = "2026-08-06T00:48:55Z"


def case_rows(case: str, values: dict[str, list], years: list = YEARS) -> list[list]:
    return [
        [None, case] + [None] * 4 + ["（％程度）、兆円程度"],
        [],
        [],
        ["年　　　度", None, None, *years],
        ["潜在成長率", None, None, 0.3, 0.3, 0.3],
        *[[name, None, None, *v] for name, v in values.items()],
        [],
    ]


def workbook(rows: list[list], sheet: str = "計数表 (長期)", stamp: str = VERSION_STAMP) -> bytes:
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = sheet
    ws.append([])
    for row in rows:
        ws.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return with_modified(buffer.getvalue(), stamp)


def with_modified(content: bytes, stamp: str) -> bytes:
    """zip の中の docProps/core.xml の更新日時を stamp に書き換える。"""
    source = zipfile.ZipFile(io.BytesIO(content))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "docProps/core.xml":
                data = re.sub(
                    rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)",
                    rb"\g<1>" + stamp.encode() + rb"\g<2>",
                    data,
                )
            target.writestr(info, data)
    return buffer.getvalue()


def three_cases(current: list[list] | None = None) -> list[list]:
    return [
        *case_rows("成長戦略実現ケース①", GROWTH),
        *case_rows("成長戦略実現ケース②", GROWTH),
        *(current if current is not None else case_rows("現状投影ケース", CURRENT)),
    ]


@pytest.fixture
def source(tmp_path):
    (tmp_path / "cao_shisan").mkdir()
    return CaoShisanSource(tmp_path)


def place(tmp_path, content: bytes) -> None:
    (tmp_path / "cao_shisan" / "keisuuhyo.xlsx").write_bytes(content)


def test_item_declares_version():
    item = CaoShisanSource.items["keisuuhyo"]
    assert set(CaoShisanSource.items) == {"keisuuhyo"}
    assert item.file == "keisuuhyo.xlsx" and item.url == URL and item.version == "2026年7月30日"


def test_load_returns_current_projection_case(tmp_path, source):
    place(tmp_path, workbook(three_cases()))
    df = source.load("keisuuhyo")
    assert df.index.equals(pd.period_range("2038", "2040", freq="Y"))
    assert list(df.columns) == ["消費者物価上昇率", "賃金上昇率"]
    assert df["消費者物価上昇率"].tolist() == [2.0, 2.0, 2.0]
    assert df["賃金上昇率"].tolist() == [2.2, 2.2, 2.2]
    assert df.dtypes.eq(float).all()


def test_other_version_is_rejected(tmp_path, source):
    place(tmp_path, workbook(three_cases(), stamp="2027-01-20T00:00:00Z"))
    with pytest.raises(CaoShisanFormatError, match="更新日時が 2027-01-20 00:00:00 で"):
        source.load("keisuuhyo")


def test_missing_sheet_is_rejected(tmp_path, source):
    place(tmp_path, workbook(three_cases(), sheet="計数表"))
    with pytest.raises(CaoShisanFormatError, match="シート「計数表 \\(長期\\)」がない"):
        source.load("keisuuhyo")


def test_missing_case_is_rejected(tmp_path, source):
    place(tmp_path, workbook(three_cases(case_rows("過去投影ケース", CURRENT))))
    with pytest.raises(CaoShisanFormatError, match="「現状投影ケース」の見出しが1つだけある形でない\\(0 個\\)"):
        source.load("keisuuhyo")


def test_gap_in_years_is_rejected(tmp_path, source):
    place(tmp_path, workbook(three_cases(case_rows("現状投影ケース", CURRENT, [2037, 2039, 2040]))))
    with pytest.raises(CaoShisanFormatError, match="年度が途切れている\\(2037 の次が 2039\\)"):
        source.load("keisuuhyo")


def test_other_last_year_is_rejected(tmp_path, source):
    place(tmp_path, workbook(three_cases(case_rows("現状投影ケース", CURRENT, [2037, 2038, 2039]))))
    with pytest.raises(CaoShisanFormatError, match="最後の年度が 2039 で、2040 でない"):
        source.load("keisuuhyo")


def test_missing_series_is_rejected(tmp_path, source):
    values = {"名目賃金上昇率": [2.2, 2.2, 2.2], "消費者物価上昇率": [2.0, 2.0, 2.0]}
    place(tmp_path, workbook(three_cases(case_rows("現状投影ケース", values))))
    with pytest.raises(CaoShisanFormatError, match="「賃金上昇率」の行が1つだけある形でない\\(0 行\\)"):
        source.load("keisuuhyo")


def test_non_numeric_value_is_rejected(tmp_path, source):
    values = {"賃金上昇率": [2.2, "…", 2.2], "消費者物価上昇率": [2.0, 2.0, 2.0]}
    place(tmp_path, workbook(three_cases(case_rows("現状投影ケース", values))))
    with pytest.raises(CaoShisanFormatError, match="2039 の賃金上昇率の値「…」が数値でない"):
        source.load("keisuuhyo")
