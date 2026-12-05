"""貿易統計の取得先(adapters/sources/providers/mof/customs.py)のテスト。

見本は実際の CSV から作った。d41ca はそのまま、d42ca001 は左から9列(合計と3か国)、
d61ma は左の3列と原油及び粗油の前後の4列に切ったもの(行はすべて残す)。
"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.mof.customs import (
    ANNUAL_KEYS,
    ANNUAL_VERSION,
    BASE_URL,
    CustomsFormatError,
    CustomsSource,
)

FIXTURES = Path(__file__).parents[4] / "fixtures" / "customs"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "customs").mkdir()
    return CustomsSource(tmp_path)


def fixture_text(key: str) -> str:
    return (FIXTURES / f"{key}.csv").read_bytes().decode("cp932")


def place(tmp_path, key: str, text: str) -> None:
    (tmp_path / "customs" / f"{key}.csv").write_bytes(text.encode("cp932"))


def lines_without(text: str, start: str) -> str:
    return "\r\n".join(line for line in text.split("\r\n") if not line.startswith(start))


def test_items_are_one_per_file():
    assert set(CustomsSource.items) == {*ANNUAL_KEYS, "d61ma"}
    assert ANNUAL_KEYS == ("d41ca", *(f"d42ca{i:03d}" for i in range(1, 10)))
    assert "d42ca010" not in CustomsSource.items and "d42ca012" not in CustomsSource.items
    item = CustomsSource.items["d42ca001"]
    assert item.file == "d42ca001.csv" and item.url == f"{BASE_URL}/d42ca001.csv"
    assert item.version == ANNUAL_VERSION
    assert CustomsSource.items["d61ma"].version is None


def test_annual_returns_exports_by_country(tmp_path, source):
    place(tmp_path, "d42ca001", fixture_text("d42ca001"))
    df = source.load("d42ca001")
    assert list(df.columns) == [("Total", ""), ("103", "R KOREA"), ("104", "N KOREA"), ("105", "CHINA")]
    assert df.columns.names == ["code", "name"]
    assert df.index.equals(pd.period_range("1979", "2025", freq="Y"))
    assert df.loc[pd.Period("1979", "Y"), ("103", "R KOREA")] == 1359726296
    assert df.dtypes.eq(float).all()


def test_world_total_has_only_total(tmp_path, source):
    place(tmp_path, "d41ca", fixture_text("d41ca"))
    df = source.load("d41ca")
    assert list(df.columns) == [("Total", "")]
    assert df.loc[pd.Period("2025", "Y"), ("Total", "")] == 110400129174


def test_annual_other_title_is_rejected(tmp_path, source):
    place(tmp_path, "d42ca001", fixture_text("d42ca001").replace("【年別】", "【月別】", 1))
    with pytest.raises(CustomsFormatError, match="年別の輸出入額の形でない"):
        source.load("d42ca001")


def test_annual_unreadable_code_is_rejected(tmp_path, source):
    place(tmp_path, "d42ca001", fixture_text("d42ca001").replace(",Exp-104,", ",Exp-X,", 1))
    with pytest.raises(CustomsFormatError, match="符号「Exp-X」が読めない"):
        source.load("d42ca001")


def test_annual_duplicated_code_is_rejected(tmp_path, source):
    place(tmp_path, "d42ca001", fixture_text("d42ca001").replace(",Exp-104,", ",Exp-103,", 1))
    with pytest.raises(CustomsFormatError, match="Exp-103 が重なっている"):
        source.load("d42ca001")


def test_annual_gap_is_rejected(tmp_path, source):
    place(tmp_path, "d42ca001", lines_without(fixture_text("d42ca001"), "2000 ,"))
    with pytest.raises(CustomsFormatError, match="2000 の行で 2001 になっている"):
        source.load("d42ca001")


def test_annual_other_version_is_rejected(tmp_path, source):
    place(tmp_path, "d42ca001", lines_without(fixture_text("d42ca001"), "2025 ,"))
    with pytest.raises(CustomsFormatError, match="最後の年が 2024 で、版"):
        source.load("d42ca001")


def test_annual_non_numeric_value_is_rejected(tmp_path, source):
    place(tmp_path, "d42ca001", fixture_text("d42ca001").replace("1359726296 ", "x", 1))
    with pytest.raises(CustomsFormatError, match="1979 の 103\\(R KOREA\\) の値「x」"):
        source.load("d42ca001")


def test_monthly_returns_crude_oil_until_last_published_month(tmp_path, source):
    place(tmp_path, "d61ma", fixture_text("d61ma"))
    df = source.load("d61ma")
    assert list(df.columns) == [("30301", "数量"), ("30301", "金額")]
    assert df.index[0] == pd.Period("1988-01", "M")
    # 2026年10〜12月はまだ公表されていない(「-」)ので含めない
    assert df.index[-1] == pd.Period("2026-09", "M")
    assert df.index.equals(pd.period_range("1988-01", "2026-09", freq="M"))
    assert df.loc[pd.Period("1988-01", "M"), ("30301", "数量")] == 17052423
    assert df.loc[pd.Period("1988-01", "M"), ("30301", "金額")] == 245924423


def test_monthly_value_after_unpublished_month_is_rejected(tmp_path, source):
    # 2026年9月の行(値あり)と10月の行(「-」)の中身を入れ替え、9月を「-」、10月を値ありにする
    lines = fixture_text("d61ma").split("\r\n")
    i = next(n for n, line in enumerate(lines) if line.startswith("2026/09,"))
    j = next(n for n, line in enumerate(lines) if line.startswith("2026/10,"))
    lines[i], lines[j] = lines[j].replace("2026/10", "2026/09"), lines[i].replace("2026/09", "2026/10")
    place(tmp_path, "d61ma", "\r\n".join(lines))
    with pytest.raises(CustomsFormatError, match="2026-09 が「-」なのに、後の 2026-10 に値がある"):
        source.load("d61ma")


def test_monthly_moved_column_is_rejected(tmp_path, source):
    place(tmp_path, "d61ma", fixture_text("d61ma").replace("(単位：KL)", "(単位：MT)", 1))
    with pytest.raises(CustomsFormatError, match="数量\\(kL\\)と金額\\(千円\\)でない"):
        source.load("d61ma")


def test_monthly_missing_code_is_rejected(tmp_path, source):
    place(tmp_path, "d61ma", fixture_text("d61ma").replace("'30301'", "'30302'", 1))
    with pytest.raises(CustomsFormatError, match="概況品コード 30301"):
        source.load("d61ma")


def test_monthly_gap_is_rejected(tmp_path, source):
    place(tmp_path, "d61ma", lines_without(fixture_text("d61ma"), "2000/06,"))
    with pytest.raises(CustomsFormatError, match="2000-06 の行で 2000-07 になっている"):
        source.load("d61ma")


def test_monthly_other_title_is_rejected(tmp_path, source):
    place(tmp_path, "d61ma", fixture_text("d61ma").replace("（輸入）", "（輸出）", 1))
    with pytest.raises(CustomsFormatError, match="月別の品目別の輸入額の形でない"):
        source.load("d61ma")
