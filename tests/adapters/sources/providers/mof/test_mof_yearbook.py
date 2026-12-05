"""普通国債の年度末の残高の取得先(mof_yearbook.py・mof_jgb_by_rate.py)のテスト。

国債統計年報の見本の Excel はテストの中で作る。行の並び(1行目の表の名前、3行目の年度の見出し、5行目の範囲と
単位、右半分の14列目の「無利子」「合計」)と値は、実際のファイル(2024nenpou04.xlsx の表12)から写した。
利率別現在額の見本の CSV の値は、data/raw/mof_jgb_by_rate/outstanding.csv から写した。
"""

import io

import openpyxl
import pandas as pd
import pytest

from adapters.sources.base import Manual, Remote, RemotePdf
from adapters.sources.providers.mof import mof_jgb_by_rate, mof_yearbook
from adapters.sources.providers.mof.mof_jgb_by_rate import MofJgbByRateFormatError, MofJgbByRateSource
from adapters.sources.providers.mof.mof_yearbook import MofYearbookFormatError, MofYearbookSource, build

TOTAL = [946646801748, 991411129792, 1027097343168, 1053652637961, 1079734399127]
NON_INTEREST = [72702637300, 69096640000, 65297640000, 50699590000, 42507890000]


def right_half(label, values) -> list:
    """表の右半分(14列目に利率の欄、17〜21列目に5つの年度の値)の行。"""
    return [None] * 13 + [label, None, None, *values]


def rows(**changes) -> list[list]:
    table = [
        [None, None, "12．国債の利率別現在額（最近5年間）"],
        [],
        right_half(None, ["令和２年度", "３", "４", "５", "６"]),
        [],
        [None, None, "内国債\n（普通国債）", *[None] * 13, "千円", "千円", "千円", "千円", "千円"],
        right_half(0.49, ["-", "-", "-", 1951008610, 57377530]),
        right_half("無利子", NON_INTEREST),
        right_half("合計", TOTAL),
    ]
    for index, row in changes.items():
        table[int(index.removeprefix("r"))] = row
    return table


def workbook(table: list[list], sheet: str = "12.国債の利率別現在額（最近5年間）") -> bytes:
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = sheet
    for row in table:
        ws.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# mof_yearbook(国債統計年報の表12)
# ---------------------------------------------------------------------------


def test_yearbook_item_declares_version():
    assert MofYearbookSource.items == {
        "nenpou04": Remote(file="2024nenpou04.xlsx", url=mof_yearbook.URL, version="令和6年度版")
    }


def test_yearbook_load_returns_total_and_non_interest(tmp_path):
    (tmp_path / "mof_yearbook").mkdir()
    (tmp_path / "mof_yearbook" / "2024nenpou04.xlsx").write_bytes(workbook(rows()))
    df = MofYearbookSource(tmp_path).load("nenpou04")
    assert df.index.equals(pd.period_range("2020", "2024", freq="Y"))
    assert list(df.columns) == ["合計", "無利子"]
    assert df["合計"].tolist() == TOTAL
    assert df["無利子"].tolist() == NON_INTEREST
    assert df.dtypes.eq(float).all()


def test_yearbook_missing_sheet_is_rejected(tmp_path):
    (tmp_path / "mof_yearbook").mkdir()
    (tmp_path / "mof_yearbook" / "2024nenpou04.xlsx").write_bytes(workbook(rows(), sheet="9.国債の名称別"))
    with pytest.raises(MofYearbookFormatError, match="シート"):
        MofYearbookSource(tmp_path).load("nenpou04")


def test_yearbook_other_title_is_rejected():
    with pytest.raises(MofYearbookFormatError, match="表の名前"):
        build(rows(r0=[None, None, "９．国債の名称別の増減額及び現在額（最近５年間）"]), "見本")


def test_yearbook_other_scope_is_rejected():
    row = [None, None, "内国債\n（普通国債及び財政投融資特別会計国債）", *[None] * 13, *["千円"] * 5]
    with pytest.raises(MofYearbookFormatError, match="範囲"):
        build(rows(r4=row), "見本")


def test_yearbook_other_unit_is_rejected():
    row = [None, None, "内国債\n（普通国債）", *[None] * 13, *["億円"] * 5]
    with pytest.raises(MofYearbookFormatError, match="単位が 千円 でない"):
        build(rows(r4=row), "見本")


def test_yearbook_other_version_is_rejected():
    header = right_half(None, ["令和元年度", "２", "３", "４", "５"])
    with pytest.raises(MofYearbookFormatError, match="最後の年度が 2023 で、版\\(令和6年度版\\)の 2024 でない"):
        build(rows(r2=header), "見本")


def test_yearbook_gap_in_years_is_rejected():
    header = right_half(None, ["令和２年度", "３", "５", "６", "７"])
    with pytest.raises(MofYearbookFormatError, match="令和3の次が令和5"):
        build(rows(r2=header), "見本")


def test_yearbook_unreadable_year_is_rejected():
    header = right_half(None, ["2020年度", "３", "４", "５", "６"])
    with pytest.raises(MofYearbookFormatError, match="最初の年度の見出し「2020年度」"):
        build(rows(r2=header), "見本")


def test_yearbook_missing_row_is_rejected():
    with pytest.raises(MofYearbookFormatError, match="「無利子」の行が1つだけある形でない\\(0 行\\)"):
        build(rows(r6=right_half("割引", NON_INTEREST)), "見本")


def test_yearbook_non_numeric_value_is_rejected():
    values = [*NON_INTEREST[:4], "-"]
    with pytest.raises(MofYearbookFormatError, match="2024 年度末の無利子「-」が数値でない"):
        build(rows(r6=right_half("無利子", values)), "見本")


# ---------------------------------------------------------------------------
# mof_jgb_by_rate(普通国債の利率別現在額、令和8年3月末)
# ---------------------------------------------------------------------------

HEADER = "fiscal_year,total,non_interest"


@pytest.fixture
def by_rate(tmp_path):
    (tmp_path / "mof_jgb_by_rate").mkdir()
    return MofJgbByRateSource(tmp_path)


def place(tmp_path, lines: list[str], header: str = HEADER) -> None:
    path = tmp_path / "mof_jgb_by_rate" / "outstanding.csv"
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")


def test_by_rate_items_declare_version():
    url = mof_jgb_by_rate.URL
    assert MofJgbByRateSource.items == {
        "zandaka04": RemotePdf(file="zandaka04.pdf", url=url, version="令和8年3月末", markers=("（令和8年3月末）",)),
        "outstanding": Manual(file="outstanding.csv", url=url, version="令和8年3月末"),
    }


def test_by_rate_load_returns_one_fiscal_year(tmp_path, by_rate):
    place(tmp_path, ["2025,11042984,439997"])
    df = by_rate.load("outstanding")
    assert df.index.equals(pd.PeriodIndex([pd.Period("2025", "Y")]))
    assert df.loc[pd.Period("2025", "Y")].tolist() == [11042984.0, 439997.0]
    assert list(df.columns) == ["合計", "無利子"]


def test_by_rate_pdf_is_not_loaded(by_rate):
    with pytest.raises(ValueError, match="zandaka04 は根拠として残す PDF"):
        by_rate.load("zandaka04")


def test_by_rate_other_header_is_rejected(tmp_path, by_rate):
    place(tmp_path, ["2025,11042984"], header="fiscal_year,total")
    with pytest.raises(MofJgbByRateFormatError, match="列の見出し"):
        by_rate.load("outstanding")


@pytest.mark.parametrize("lines", [[], ["2025,11042984,439997", "2025,11042984,439997"]])
def test_by_rate_not_one_row_is_rejected(tmp_path, by_rate, lines):
    place(tmp_path, lines)
    with pytest.raises(MofJgbByRateFormatError, match="1行でない"):
        by_rate.load("outstanding")


def test_by_rate_other_version_is_rejected(tmp_path, by_rate):
    place(tmp_path, ["2026,11200000,400000"])
    with pytest.raises(MofJgbByRateFormatError, match="年度が「2026」で、版\\(令和8年3月末\\)の 2025 でない"):
        by_rate.load("outstanding")


@pytest.mark.parametrize(
    ("line", "message"),
    [("2025,,439997", "合計「」が空か数値でない"), ("2025,11042984,44兆円", "無利子「44兆円」が空か数値でない")],
)
def test_by_rate_non_numeric_value_is_rejected(tmp_path, by_rate, line, message):
    place(tmp_path, [line])
    with pytest.raises(MofJgbByRateFormatError, match=message):
        by_rate.load("outstanding")
