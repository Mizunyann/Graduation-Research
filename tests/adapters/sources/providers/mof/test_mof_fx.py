"""外貨準備と外国為替資金特別会計の取得先(mof_fx_reserves.py・mof_fx_fund.py)のテスト。

見本は実際のファイル(tests/fixtures/mof_fx_reserves/0806.html と tests/fixtures/mof_fx_fund/gaitametokkai_20261109.xlsx、
2026年11月16日に取得)。外貨準備の食い違いのテストは、見本の一部を書き換えて行う。外為特会の食い違いのテストは、
見本のシートの行を読んで書き換え、build に渡して行う。
"""

import io
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from adapters.sources.base import Remote
from adapters.sources.providers.mof import mof_fx_fund, mof_fx_reserves
from adapters.sources.providers.mof.mof_fx_fund import MofFxFundFormatError, MofFxFundSource, build
from adapters.sources.providers.mof.mof_fx_reserves import MofFxReservesFormatError, MofFxReservesSource

FIXTURES = Path(__file__).parents[4] / "fixtures"
RESERVES = FIXTURES / "mof_fx_reserves" / "0806.html"
FUND = FIXTURES / "mof_fx_fund" / "gaitametokkai_20261109.xlsx"


# ---------------------------------------------------------------------------
# mof_fx_reserves(外貨準備等の状況)
# ---------------------------------------------------------------------------


def reserves_text() -> str:
    return RESERVES.read_text(encoding="utf-8")


@pytest.fixture
def reserves(tmp_path):
    (tmp_path / "mof_fx_reserves").mkdir()
    return MofFxReservesSource(tmp_path)


def place_reserves(tmp_path, text: str) -> None:
    (tmp_path / "mof_fx_reserves" / "0806.html").write_bytes(text.encode("utf-8"))


def test_reserves_item_declares_version():
    assert MofFxReservesSource.items == {
        "reserves0806": Remote(file="0806.html", url=mof_fx_reserves.URL, version="令和8年6月末")
    }


def test_reserves_load_returns_table_one(tmp_path, reserves):
    place_reserves(tmp_path, reserves_text())
    df = reserves.load("reserves0806")
    assert list(df.columns) == ["金額"]
    assert len(df) == 19
    assert df.index[0] == "Ａ．外貨準備" and df.index[-1] == "Ｂ．その他外貨資産"
    assert df.loc["１．外貨", "金額"] == 1090515
    assert df.loc["Ａ．外貨準備", "金額"] == 1287476
    assert pd.isna(df.loc["うち：本邦発行体分", "金額"])  # 「-」
    assert df.loc["（重量［百万トロイオンス］）", "金額"] == 27.2  # 「(27.20)」
    assert df["金額"].dtype == float


def test_reserves_other_month_is_rejected(tmp_path, reserves):
    place_reserves(tmp_path, reserves_text().replace("令和8年6月末", "令和8年7月末"))
    with pytest.raises(MofFxReservesFormatError, match="令和8年6月末の版でない"):
        reserves.load("reserves0806")


def test_reserves_other_unit_is_rejected(tmp_path, reserves):
    place_reserves(tmp_path, reserves_text().replace("（百万ドル単位）", "（億ドル単位）"))
    with pytest.raises(MofFxReservesFormatError, match="単位"):
        reserves.load("reserves0806")


def test_reserves_other_first_row_is_rejected(tmp_path, reserves):
    place_reserves(tmp_path, reserves_text().replace("Ａ．外貨準備</th>", "Ⅱ．短期の外貨建債務等</th>", 1))
    with pytest.raises(MofFxReservesFormatError, match="1行目が「Ａ．外貨準備」でない"):
        reserves.load("reserves0806")


def test_reserves_missing_foreign_currency_row_is_rejected(tmp_path, reserves):
    place_reserves(tmp_path, reserves_text().replace("１．外貨</th>", "１．外貨建資産</th>", 1))
    with pytest.raises(MofFxReservesFormatError, match="「１．外貨」の行がない"):
        reserves.load("reserves0806")


def test_reserves_non_numeric_value_is_rejected(tmp_path, reserves):
    place_reserves(tmp_path, reserves_text().replace(">1,090,515<", ">約1.1兆ドル<", 1))
    with pytest.raises(MofFxReservesFormatError, match="１．外貨 の値「約1.1兆ドル」"):
        reserves.load("reserves0806")


# ---------------------------------------------------------------------------
# mof_fx_fund(外国為替資金特別会計)
# ---------------------------------------------------------------------------


def fund_rows() -> list[list]:
    book = openpyxl.load_workbook(FUND, read_only=True, data_only=True)
    return [list(r) for r in book.worksheets[0].iter_rows(values_only=True)]


def replace_label(rows: list[list], old: str, new: str) -> list[list]:
    return [[new if v == old else v for v in r] for r in rows]


def test_fund_item_declares_version():
    assert MofFxFundSource.items == {
        "gaitametokkai": Remote(file="gaitametokkai_20261109.xlsx", url=mof_fx_fund.URL, version="令和7年度")
    }


def test_fund_load_returns_yield_table(tmp_path):
    (tmp_path / "mof_fx_fund").mkdir()
    (tmp_path / "mof_fx_fund" / "gaitametokkai_20261109.xlsx").write_bytes(FUND.read_bytes())
    df = MofFxFundSource(tmp_path).load("gaitametokkai")
    assert list(df.index) == ["運用収入", "運用資産平残", "運用資産利回り"]
    assert list(df.columns) == ["令和7年度", "対前年度比増減額"]
    assert df.loc["運用資産利回り", "令和7年度"] == 0.0243
    assert df.loc["運用収入", "令和7年度"] == 3811173
    assert df.loc["運用資産平残", "令和7年度"] == 156565881
    assert df.dtypes.eq(float).all()


def test_fund_two_sheets_are_rejected(tmp_path):
    book = openpyxl.load_workbook(io.BytesIO(FUND.read_bytes()))
    book.create_sheet("R６年度")
    buffer = io.BytesIO()
    book.save(buffer)
    (tmp_path / "mof_fx_fund").mkdir()
    (tmp_path / "mof_fx_fund" / "gaitametokkai_20261109.xlsx").write_bytes(buffer.getvalue())
    with pytest.raises(MofFxFundFormatError, match="シートが 2 枚"):
        MofFxFundSource(tmp_path).load("gaitametokkai")


def test_fund_other_version_is_rejected():
    title = "令和７年度　外国為替資金特別会計の外貨建資産の内訳及び運用収入の内訳等"
    rows = replace_label(fund_rows(), title, title.replace("令和７年度", "令和８年度"))
    with pytest.raises(MofFxFundFormatError, match="令和7年度の版でない"):
        build(rows, "見本")


def test_fund_missing_section_is_rejected():
    section = "3.　外貨定期預け金及び外貨証券に係る運用資産利回り"
    rows = replace_label(fund_rows(), section, "3.　運用資産利回り")
    with pytest.raises(MofFxFundFormatError, match="表が1つだけある形でない\\(0 個\\)"):
        build(rows, "見本")


def test_fund_missing_row_is_rejected():
    rows = replace_label(fund_rows(), "運用資産利回り", "利回り")
    with pytest.raises(MofFxFundFormatError, match="「運用資産利回り」の行が1つだけある形でない\\(0 行\\)"):
        build(rows, "見本")


def test_fund_non_numeric_value_is_rejected():
    rows = [[*r[:7], "－", *r[8:]] if len(r) > 1 and r[1] == "運用資産利回り" else r for r in fund_rows()]
    with pytest.raises(MofFxFundFormatError, match="運用資産利回り\\(令和7年度\\)「－」が数値でない"):
        build(rows, "見本")
