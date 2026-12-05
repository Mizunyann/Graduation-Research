"""消費者物価指数の取得先(adapters/sources/providers/estat/estat_cpi.py)のテスト。

見本は実際の中分類指数(cpi)の CSV を、左から4列に切ったもの(月はすべて残す)。
"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.estat.estat_cpi import (
    DOWNLOAD_URL,
    VERSION,
    EstatCpiFormatError,
    EstatCpiSource,
)

FIXTURE = Path(__file__).parents[4] / "fixtures" / "estat_cpi" / "cpi.csv"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "estat_cpi").mkdir()
    return EstatCpiSource(tmp_path)


def place(tmp_path, key: str, text: str) -> None:
    (tmp_path / "estat_cpi" / f"{key}.csv").write_bytes(text.encode("cp932"))


def fixture_text() -> str:
    return FIXTURE.read_bytes().decode("cp932")


def without_month(text: str, month: str) -> str:
    lines = text.split("\r\n")
    return "\r\n".join(line for line in lines if not line.startswith(f"{month},"))


def replace_month(text: str, month: str, new: str) -> str:
    lines = text.split("\r\n")
    return "\r\n".join(new if line.startswith(f"{month},") else line for line in lines)


def test_items_are_one_per_file():
    assert set(EstatCpiSource.items) == {"cpi", "cpi_sa"}
    item = EstatCpiSource.items["cpi"]
    assert item.file == "cpi.csv" and item.url == DOWNLOAD_URL and item.version == VERSION
    assert item.params == {"statInfId": "000040482943", "fileKind": "1"}
    assert EstatCpiSource.items["cpi_sa"].params["statInfId"] == "000040482947"


def test_load_returns_declared_series_for_all_months(tmp_path, source):
    place(tmp_path, "cpi", fixture_text())
    df = source.load("cpi")
    assert list(df.columns) == ["0161"]
    assert df.index[0] == pd.Period("1970-01", "M")
    assert df.index.equals(pd.period_range("1970-01", df.index[-1], freq="M"))
    assert df.loc[pd.Period("1970-01", "M"), "0161"] == 27.5
    assert df.loc[pd.Period("1994-01", "M"), "0161"] == 86.1
    assert df.dtypes.eq(float).all()


def test_other_name_is_rejected(tmp_path, source):
    place(tmp_path, "cpi", fixture_text().replace(",生鮮食品を除く総合,", ",生鮮食品を除く,", 1))
    with pytest.raises(EstatCpiFormatError, match="0161 の名前が宣言と食い違う"):
        source.load("cpi")


def test_missing_code_is_rejected(tmp_path, source):
    place(tmp_path, "cpi", fixture_text().replace(",0161,", ",0999,", 1))
    with pytest.raises(EstatCpiFormatError, match="類・品目符号 0161"):
        source.load("cpi")


def test_other_file_is_rejected(tmp_path, source):
    # 中分類指数のファイルを季節調整済指数の key に置いた場合
    place(tmp_path, "cpi_sa", fixture_text())
    with pytest.raises(EstatCpiFormatError, match="類・品目符号 0902"):
        source.load("cpi_sa")


def test_gap_in_months_is_rejected(tmp_path, source):
    place(tmp_path, "cpi", without_month(fixture_text(), "200006"))
    with pytest.raises(EstatCpiFormatError, match="2000-05 の次の行が 2000-06 でない"):
        source.load("cpi")


def test_other_first_month_is_rejected(tmp_path, source):
    place(tmp_path, "cpi", without_month(fixture_text(), "197001"))
    with pytest.raises(EstatCpiFormatError, match="最初の行が 1970-01 でない"):
        source.load("cpi")


def test_empty_value_is_rejected(tmp_path, source):
    place(tmp_path, "cpi", replace_month(fixture_text(), "199401", "199401,86.1,,86.0"))
    with pytest.raises(EstatCpiFormatError, match="1994-01 の 0161 の値「」が数値でない"):
        source.load("cpi")


def test_other_base_is_rejected(tmp_path, source):
    # 2025年1月の値を大きくして、2025年の平均を100から外す
    place(tmp_path, "cpi", replace_month(fixture_text(), "202501", "202501,120.0,120.0,120.0"))
    with pytest.raises(EstatCpiFormatError, match="2025 年の平均が100でない"):
        source.load("cpi")


def test_broken_header_is_rejected(tmp_path, source):
    place(tmp_path, "cpi", "\r\n".join(fixture_text().split("\r\n")[1:]))
    with pytest.raises(EstatCpiFormatError, match="見出し"):
        source.load("cpi")
