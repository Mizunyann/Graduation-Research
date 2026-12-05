"""予算書・決算書データベースの取得先(adapters/sources/providers/mof/mof_budget.py)のテスト。

見本の zip はテストの中で作る。CSV の見出しと行は、実際のファイル(DL202611001.zip・DL202621001.zip の b.csv)から写した。
"""

import csv
import io
import zipfile

import pytest

from adapters.sources.providers.mof.mof_budget import BASE_URL, MofBudgetFormatError, MofBudgetSource

INITIAL_HEADER = [
    "所管", "組織", "項コード", "主要経費別分類コード", "目的別分類コード", "財政法公債金対象非対象別分類コード",
    "経済性質別分類コード", "使途別分類コード", "目別分類コード", "項名", "目名",
    "令和8年度要求額(千円)", "前年度予算額(千円)", "比較増△減額(千円)",
]
INITIAL_ROWS = [
    ["皇室費", "皇室費", "001", "95", "011", "2", "12", "9", "99", "内廷費", "(内廷費)", "324000", "324000", "0"],
    ["内閣府", "内閣本府", "015", "13", "073", "2", "71", "5", "16", "沖縄政策費",
     "沖縄科学技術大学院大学学園補助金", "18879083", "20661528", "-1782445"],
    ["内閣府", "内閣本府", "015", "13", "073", "1", "92", "5", "16", "沖縄政策費",
     "沖縄科学技術大学院大学学園施設整備費補助金", "1202470", "1673270", "-470800"],
]
SUPPLEMENTARY_HEADER = [
    "所管", "組織", "項コード", "主要経費別分類コード", "目的別分類コード", "財政法公債金対象非対象別分類コード",
    "経済性質別分類コード", "使途別分類コード", "目別分類コード", "項名", "目名",
    "令和8年度成立予算額(千円)", "補正要求追加額(千円)", "補正要求修正減少額(千円)", "補正要求差引額(千円)",
    "改令和8年度予算額(千円)",
]
SUPPLEMENTARY_ROWS = [
    ["内閣府", "内閣本府", "001", "", "", "", "", "", "", "内閣本府共通費", "", "29729996", "0", "0", "0", "29729996"],
]


def archive(header: list[str], rows: list[list[str]], name: str = "DL202611001b.csv") -> bytes:
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows([header, *rows])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(name[: -len("b.csv")] + "a.csv" if name.endswith("b.csv") else "income.csv", "主管\n")
        z.writestr(name, text.getvalue().encode("utf-8-sig"))
    return buffer.getvalue()


@pytest.fixture
def source(tmp_path):
    (tmp_path / "mof_budget").mkdir()
    return MofBudgetSource(tmp_path)


def place(tmp_path, file: str, content: bytes) -> None:
    (tmp_path / "mof_budget" / file).write_bytes(content)


def test_items_declare_four_budgets():
    items = MofBudgetSource.items
    assert set(items) == {"fy2025_initial", "fy2025_supplementary", "fy2026_initial", "fy2026_supplementary"}
    assert items["fy2025_initial"].url == f"{BASE_URL}/2025/csv/DL202511001.zip"
    assert items["fy2025_initial"].version == "令和7年度一般会計予算(修正成立)"
    assert items["fy2026_supplementary"].file == "DL202621001.zip"


def test_initial_returns_science_rows(tmp_path, source):
    place(tmp_path, "DL202611001.zip", archive(INITIAL_HEADER, INITIAL_ROWS))
    df = source.load("fy2026_initial")
    assert list(df.columns) == [
        "所管", "組織", "項コード", "主要経費別分類コード", "項名", "目名", "令和8年度要求額(千円)", "前年度予算額(千円)",
    ]
    assert len(df) == 2 and (df["主要経費別分類コード"] == "13").all()
    assert df["令和8年度要求額(千円)"].sum() == 18879083 + 1202470
    assert df["前年度予算額(千円)"].dtype == float


def test_supplementary_without_science_rows_is_empty(tmp_path, source):
    place(tmp_path, "DL202621001.zip", archive(SUPPLEMENTARY_HEADER, SUPPLEMENTARY_ROWS, "DL202621001b.csv"))
    df = source.load("fy2026_supplementary")
    assert df.empty
    assert "補正要求差引額(千円)" in df.columns


def test_other_year_is_rejected(tmp_path, source):
    # 2026年度の CSV を2025年度の key に置いた場合
    place(tmp_path, "DL202511001.zip", archive(INITIAL_HEADER, INITIAL_ROWS))
    with pytest.raises(MofBudgetFormatError, match="令和7年度要求額\\(千円\\) がない"):
        source.load("fy2025_initial")


def test_missing_code_field_is_rejected(tmp_path, source):
    header = [h if h != "主要経費別分類コード" else "主要経費コード" for h in INITIAL_HEADER]
    place(tmp_path, "DL202611001.zip", archive(header, INITIAL_ROWS))
    with pytest.raises(MofBudgetFormatError, match="列 主要経費別分類コード がない"):
        source.load("fy2026_initial")


def test_not_zip_is_rejected(tmp_path, source):
    place(tmp_path, "DL202611001.zip", b"<html>not found</html>")
    with pytest.raises(MofBudgetFormatError, match="zip でない"):
        source.load("fy2026_initial")


def test_missing_expenditure_csv_is_rejected(tmp_path, source):
    place(tmp_path, "DL202611001.zip", archive(INITIAL_HEADER, INITIAL_ROWS, "DL202611001c.csv"))
    with pytest.raises(MofBudgetFormatError, match="歳出の CSV"):
        source.load("fy2026_initial")


def test_non_numeric_amount_is_rejected(tmp_path, source):
    rows = [list(r) for r in INITIAL_ROWS]
    rows[1][11] = "－"
    place(tmp_path, "DL202611001.zip", archive(INITIAL_HEADER, rows))
    with pytest.raises(MofBudgetFormatError, match="沖縄科学技術大学院大学学園補助金 の「令和8年度要求額\\(千円\\)」の値「－」"):
        source.load("fy2026_initial")


def test_short_row_is_rejected(tmp_path, source):
    rows = [list(r) for r in INITIAL_ROWS]
    rows[1] = rows[1][:-1]
    place(tmp_path, "DL202611001.zip", archive(INITIAL_HEADER, rows))
    with pytest.raises(MofBudgetFormatError, match="欄の数が見出しと違う"):
        source.load("fy2026_initial")
