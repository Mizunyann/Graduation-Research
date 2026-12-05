"""財政統計の取得先(adapters/sources/providers/mof/mof_fiscal_stats.py)のテスト。

実際のファイル(230〜490KB)は大きいため、見本の Excel はテストの中で作る。見出しと値は実際のファイル
(20.xlsx・08.xlsx・09.xlsx)から写し、年度は数年分に減らした。見本の決算の最後の年度に合わせて、
版を確かめるテスト以外では、決算の最後の年度を差し替えて読む。
"""

import io

import numpy as np
import openpyxl
import pandas as pd
import pytest

from adapters.sources.providers.mof import mof_fiscal_stats
from adapters.sources.providers.mof.mof_fiscal_stats import (
    BASE_URL,
    VERSION,
    MofFiscalStatsFormatError,
    MofFiscalStatsSource,
)

S = "　"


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


def year(text: str) -> pd.Period:
    return pd.Period(text, "Y")


@pytest.fixture
def source(tmp_path):
    (tmp_path / "mof_fiscal_stats").mkdir()
    return MofFiscalStatsSource(tmp_path)


def place(tmp_path, number: str, content: bytes) -> None:
    (tmp_path / "mof_fiscal_stats" / f"{number}.xlsx").write_bytes(content)


def last_settlement(monkeypatch, text: str) -> None:
    monkeypatch.setattr(mof_fiscal_stats, "LAST_SETTLEMENT", year(text))


def test_items_declare_version():
    assert set(MofFiscalStatsSource.items) == {"t20", "t08", "t09"}
    item = MofFiscalStatsSource.items["t09"]
    assert item.file == "09.xlsx" and item.url == f"{BASE_URL}/09.xlsx"
    assert item.version == VERSION == "2024年度決算まで"


# ---- 第20表 ----


def t20_sheet(era_year: str, value, title: bool = False) -> list[list]:
    return [
        ["第20表　昭和42年度以降主要経費別分類による一般会計歳出予算現額及び決算額"] if title else [],
        [None, None, None, None, None, "（単位：千円）"],
        [S.join(era_year) + f"{S}年{S}度"],
        [None, f"主{S}要{S}経{S}費{S}別", None, f"予{S}算{S}現{S}額", f"決{S}算{S}額", f"差{S}引{S}額"],
        [],
        [None, "（文教及び科学振興費）"],
        [None, "科学技術振興費", None, 678558987, value, 10480333],
    ]


def t20_book(first_value=668078654, second_label="平成７") -> bytes:
    return workbook(
        {
            "平成6": t20_sheet("平成６", first_value, title=True),
            "平成7": t20_sheet(second_label, 891516794),
            "（注）": [[], [None, "（注）１．予算現額は、…"]],
        }
    )


def test_t20_returns_science_budget(tmp_path, source, monkeypatch):
    last_settlement(monkeypatch, "1995")
    place(tmp_path, "20", t20_book())
    df = source.load("t20")
    assert list(df.columns) == ["科学技術振興費"]
    assert df.index.equals(pd.period_range("1994", "1995", freq="Y"))
    assert df.loc[year("1994"), "科学技術振興費"] == 668078654


def test_t20_other_version_is_rejected(tmp_path, source):
    place(tmp_path, "20", t20_book())
    with pytest.raises(MofFiscalStatsFormatError, match="決算の最後の年度が 1995"):
        source.load("t20")


def test_t20_gap_is_rejected(tmp_path, source, monkeypatch):
    last_settlement(monkeypatch, "1996")
    place(tmp_path, "20", t20_book(second_label="平成８"))
    with pytest.raises(MofFiscalStatsFormatError, match="年度が 1996 で、1995 でない"):
        source.load("t20")


def test_t20_non_numeric_value_is_rejected(tmp_path, source, monkeypatch):
    last_settlement(monkeypatch, "1995")
    place(tmp_path, "20", t20_book(first_value="…"))
    with pytest.raises(MofFiscalStatsFormatError, match="1994 の科学技術振興費 の値「…」"):
        source.load("t20")


# ---- 第8表 ----


def t08_sheet(title: str, labels: list[str], body: list[list]) -> list[list]:
    header = [None, None, None]
    kinds = [None, None, None]
    for label in labels:
        header += [label, None]
        kinds += [f"歳{S * 3}入", f"歳{S * 3}出"]
    return [[], [], [title, *[None] * (len(header) - 2), "（単位：千円）"], header, kinds, [], *body]


def t08_book(**changes) -> bytes:
    """2003〜2008年度を3つのシートに分けた見本。値は実際の第8表から写した(2003〜2005年度は石油特会の勘定)。"""
    sheets = {
        "昭和45－平成17年度": t08_sheet(
            "（その3）昭和45～平成17年度",
            ["平成15年度", "16", "17"],
            [
                ["石油及びエネルギー需給", None, None, None, None, None, None, None, None],
                ["構造高度化対策", None, None, None, None, None, None, None, None],
                [None, "石炭勘定", None, 92041570, 23811167, 128701781, 54077417, 120498368, 51153734],
                [None, "石油及びエネルギー需給", None, 1592590325, 1132273904, 2182342263, 1751079438, 2549937417, 2180885536],
                [None, "構造高度化勘定", None, None, None, None, None, None, None],
                ["特定国有財産整備", None, None, 1, 1, 1, 1, 1, 1],
            ],
        ),
        "平成18－28年度": t08_sheet(
            "（その4）平成18～28年度",
            ["平成18年度", "19"],
            [
                ["エネルギー対策", None, None, None, None, None, None],
                [None, "エネルギー需給勘定", None, "-", "-", 2331679620, 2030482101],
                [None, "原子力損害賠償支援勘定", None, "-", "-", "-", "-"],
            ],
        ),
        "平成29－令和6年度": t08_sheet(
            "（その5）平成29～令和6年度",
            ["平成20年度"],
            [
                ["エネルギー対策", None, None, None, None],
                [None, "エネルギー需給勘定", None, 2435608503, 2149232067],
            ],
        ),
    }
    for name, rows in changes.items():
        sheets[name] = rows
    return workbook(sheets)


def test_t08_joins_split_names(tmp_path, source, monkeypatch):
    last_settlement(monkeypatch, "2008")
    place(tmp_path, "08", t08_book())
    df = source.load("t08")
    assert df.index.equals(pd.period_range("2003", "2008", freq="Y"))
    assert ("石油及びエネルギー需給構造高度化対策", "石油及びエネルギー需給構造高度化勘定") in df.columns
    assert ("石油及びエネルギー需給構造高度化対策", "石炭勘定") in df.columns
    assert ("特定国有財産整備", "") not in df.columns
    assert df.loc[year("2003"), ("石油及びエネルギー需給構造高度化対策", "石炭勘定")] == 23811167
    assert df.loc[year("2007"), ("エネルギー対策", "エネルギー需給勘定")] == 2030482101
    assert np.isnan(df.loc[year("2006"), ("エネルギー対策", "エネルギー需給勘定")])
    # 値のない勘定(原子力損害賠償支援勘定はこの期間にまだない)は列にしない
    assert ("エネルギー対策", "原子力損害賠償支援勘定") not in df.columns


def test_t08_missing_sheet_is_rejected(tmp_path, source):
    content = workbook({"昭和45－平成17年度": [[]]})
    place(tmp_path, "08", content)
    with pytest.raises(MofFiscalStatsFormatError, match="シート「平成18－28年度」「平成29－令和6年度」がない"):
        source.load("t08")


def test_t08_gap_between_sheets_is_rejected(tmp_path, source, monkeypatch):
    last_settlement(monkeypatch, "2009")
    third = t08_sheet(
        "（その5）平成29～令和6年度",
        ["平成21年度"],
        [["エネルギー対策"], [None, "エネルギー需給勘定", None, 1, 2]],
    )
    place(tmp_path, "08", t08_book(**{"平成29－令和6年度": third}))
    with pytest.raises(MofFiscalStatsFormatError, match="2007 の次が 2009"):
        source.load("t08")


def test_t08_wrong_column_kinds_are_rejected(tmp_path, source, monkeypatch):
    last_settlement(monkeypatch, "2008")
    third = t08_sheet("（その5）", ["平成20年度"], [["エネルギー対策"], [None, "エネルギー需給勘定", None, 1, 2]])
    third[4][3:5] = [f"歳{S * 3}出", f"歳{S * 3}入"]
    place(tmp_path, "08", t08_book(**{"平成29－令和6年度": third}))
    with pytest.raises(MofFiscalStatsFormatError, match="歳入・歳出の順でない"):
        source.load("t08")


# ---- 第9表 ----


def t09_block(name: str, labels: list[str], accounts: list[tuple[str, list[list]]]) -> list[list]:
    rows = [[name], [], ["年度\n項目", None, None, None, *labels]]
    for account, items in accounts:
        rows += [[account], ["歳　　入"], [None, "雑収入", None, None, *[1] * len(labels)], ["合計"]]
        rows += [["歳　　出"], *[[None, item, None, None, *values] for item, *values in items], ["合計"]]
    return rows + [["（注）1.…"]]


LABELS = ["令和5年度", "6", "7\n（補正予算）", "8\n（当初予算）"]


def t09_book(labels=None, energy_items=None) -> bytes:
    labels = labels or LABELS
    energy = energy_items or [
        ["燃料安定供給対策費", 167049929, 187235482, 295447170, 275409811],
        ["国債整理基金特別会計へ繰入", "－", 1396504769, 1489582114, 1491959861],
    ]
    rows = [
        ["第９表　平成15年度以降特別会計項別歳入歳出決算、予算"],
        *t09_block("地震再保険特別会計", labels, [("（地震再保険勘定）", [["再保険費", 1, 2, 3, 4]])]),
        *t09_block(
            "エネルギー対策特別会計",
            labels,
            [
                ("（エネルギー需給勘定）", energy),
                ("（原子力損害賠償支援勘定）", [["国債整理基金特別会計へ繰入", 1, 2, 3, 4]]),
            ],
        ),
        *t09_block("電源開発促進対策特別会計", labels, [("（電源利用勘定）", [["電源利用対策費", "-", "-", "-", "-"]])]),
        *t09_block(
            "石油及びエネルギー需給構造高度化対策特別会計",
            labels,
            [("石油及びエネルギー需給構造高度化勘定", [["石油安定供給対策費", "-", "-", "-", "-"]])],
        ),
    ]
    return workbook({"第９表": rows, "続き1": [[]]})


def test_t09_returns_items_with_kinds(tmp_path, source):
    place(tmp_path, "09", t09_book())
    df = source.load("t09")
    assert df.index.tolist() == [
        (year("2023"), "決算"),
        (year("2024"), "決算"),
        (year("2025"), "補正後予算"),
        (year("2026"), "当初予算"),
    ]
    key = ("エネルギー対策", "エネルギー需給勘定", "国債整理基金特別会計へ繰入")
    assert df.loc[(year("2025"), "補正後予算"), key] == 1489582114
    assert np.isnan(df.loc[(year("2023"), "決算"), key])  # 全角の「－」
    assert ("エネルギー対策", "原子力損害賠償支援勘定", "国債整理基金特別会計へ繰入") in df.columns
    assert not any(c[0] == "地震再保険" for c in df.columns)
    # 歳入の項は返さない
    assert not any(c[2] == "雑収入" for c in df.columns)


def test_t09_other_version_is_rejected(tmp_path, source):
    labels = ["令和6年度", "7", "8\n（補正予算）", "9\n（当初予算）"]
    place(tmp_path, "09", t09_book(labels=labels))
    with pytest.raises(MofFiscalStatsFormatError, match="決算の最後の年度が 2025"):
        source.load("t09")


def test_t09_wrong_budget_columns_are_rejected(tmp_path, source):
    labels = ["令和5年度", "6", "7\n（当初予算）", "8\n（当初予算）"]
    place(tmp_path, "09", t09_book(labels=labels))
    with pytest.raises(MofFiscalStatsFormatError, match="予算の列が"):
        source.load("t09")


def test_t09_duplicated_item_is_rejected(tmp_path, source):
    items = [["燃料安定供給対策費", 1, 2, 3, 4], ["燃料安定供給対策費", 1, 2, 3, 4]]
    place(tmp_path, "09", t09_book(energy_items=items))
    with pytest.raises(MofFiscalStatsFormatError, match="燃料安定供給対策費 が重なっている"):
        source.load("t09")


def test_t09_non_numeric_value_is_rejected(tmp_path, source):
    items = [["燃料安定供給対策費", 1, "x", 3, 4]]
    place(tmp_path, "09", t09_book(energy_items=items))
    with pytest.raises(MofFiscalStatsFormatError, match="値「x」が数値でも値のない印でもない"):
        source.load("t09")


def test_unreadable_year_label_is_rejected(tmp_path, source):
    labels = ["5", "6", "7\n（補正予算）", "8\n（当初予算）"]
    place(tmp_path, "09", t09_book(labels=labels))
    with pytest.raises(MofFiscalStatsFormatError, match="年度の見出し「5」が読めない"):
        source.load("t09")
