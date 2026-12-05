"""財政融資資金現在高の取得先(adapters/sources/providers/mof/mof_filp.py)のテスト。

見本は実際のページ(tests/fixtures/mof_filp/zaiyuu0806.html、2026年11月16日に取得)。食い違いのテストは、
見本の一部を書き換えて行う。
"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.base import Remote
from adapters.sources.providers.mof.mof_filp import URL, MofFilpFormatError, MofFilpSource

FIXTURE = Path(__file__).parents[4] / "fixtures" / "mof_filp" / "zaiyuu0806.html"


def fixture_text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


@pytest.fixture
def source(tmp_path):
    (tmp_path / "mof_filp").mkdir()
    return MofFilpSource(tmp_path)


def place(tmp_path, text: str) -> None:
    (tmp_path / "mof_filp" / "zaiyuu0806.html").write_bytes(text.encode("utf-8"))


def test_item_declares_version():
    assert MofFilpSource.items == {"zaiyuu0806": Remote(file="zaiyuu0806.html", url=URL, version="令和8年6月末")}


def test_load_returns_asset_table(tmp_path, source):
    place(tmp_path, fixture_text())
    df = source.load("zaiyuu0806")
    assert list(df.columns) == ["金額", "割合", "前月末比", "前年度末比"]
    assert df.index[0] == "現金預金" and df.index[-1] == "計"
    assert df.loc["貸付金", "金額"] == 1193624
    assert df.loc["貸付金", "前年度末比"] == -5238
    assert df.loc["一般会計及び特別会計貸付金", "金額"] == 93201
    assert pd.isna(df.loc["売戻条件付利付国債", "金額"])  # 「－」
    assert df.dtypes.eq(float).all()


def test_other_month_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("令和8年6月末", "令和8年7月末"))
    with pytest.raises(MofFilpFormatError, match="令和8年6月末の版でない"):
        source.load("zaiyuu0806")


def test_other_unit_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("単位：億円", "単位：兆円"))
    with pytest.raises(MofFilpFormatError, match="単位"):
        source.load("zaiyuu0806")


def test_missing_asset_table_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("（資産の部）</caption>", "（資産）</caption>"))
    with pytest.raises(MofFilpFormatError, match="「（資産の部）」の表が1つだけある形でない\\(0 個\\)"):
        source.load("zaiyuu0806")


def test_other_header_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace(">前月末現在高に<br>対する増減(△)<", ">前月末比<", 1))
    with pytest.raises(MofFilpFormatError, match="列の見出し"):
        source.load("zaiyuu0806")


def test_missing_loans_row_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace(">貸付金<", ">貸出金<", 1))
    with pytest.raises(MofFilpFormatError, match="「貸付金」の行がない"):
        source.load("zaiyuu0806")


def test_non_numeric_value_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace('<div align="right">1,193,624</div>', '<div align="right">約119兆</div>', 1))
    with pytest.raises(MofFilpFormatError, match="貸付金 の 金額 の値「約119兆」"):
        source.load("zaiyuu0806")
