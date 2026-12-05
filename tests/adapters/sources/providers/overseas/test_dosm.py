"""マレーシア統計局の取得先(adapters/sources/providers/overseas/dosm.py)のテスト。見本は実際の CSV そのもの。"""

from pathlib import Path

import pandas as pd
import pytest

from adapters.sources.providers.overseas.dosm import URL, DosmFormatError, DosmSource

FIXTURE = Path(__file__).parents[4] / "fixtures" / "dosm" / "gdp_qtr_real_sa.csv"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "dosm").mkdir()
    return DosmSource(tmp_path)


def fixture_text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


def place(tmp_path, text: str) -> None:
    (tmp_path / "dosm" / "gdp_qtr_real_sa.csv").write_text(text, encoding="utf-8")


def without_line(text: str, start: str) -> str:
    return "".join(l for l in text.splitlines(keepends=True) if not l.startswith(start))


def test_item_declares_csv():
    item = DosmSource.items["gdp"]
    assert set(DosmSource.items) == {"gdp"}
    assert item.file == "gdp_qtr_real_sa.csv" and item.url == URL and item.version is None


def test_load_returns_gdp(tmp_path, source):
    place(tmp_path, fixture_text())
    df = source.load("gdp")
    assert list(df.columns) == ["GDP"]
    assert df.index[0] == pd.Period("2015Q1", "Q")
    assert df.index.equals(pd.period_range("2015Q1", df.index[-1], freq="Q"))
    assert df.loc[pd.Period("2015Q1", "Q"), "GDP"] == 289405.0
    assert df.dtypes.eq(float).all()


def test_other_fields_are_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("series,date,value", "date,value", 1))
    with pytest.raises(DosmFormatError, match="列名が series,date,value でない"):
        source.load("gdp")


def test_growth_series_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text() + "growth_qoq,2026-04-01,2.5\n")
    with pytest.raises(DosmFormatError, match="水準でない系列「growth_qoq」"):
        source.load("gdp")


def test_unreadable_date_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("abs,2015-04-01,", "abs,2015Q2,", 1))
    with pytest.raises(DosmFormatError, match="日付「2015Q2」が読めない"):
        source.load("gdp")


def test_date_not_quarter_start_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("abs,2015-04-01,", "abs,2015-05-01,", 1))
    with pytest.raises(DosmFormatError, match="四半期の初日でない"):
        source.load("gdp")


def test_duplicated_period_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text() + "abs,2015-04-01,1.0\n")
    with pytest.raises(DosmFormatError, match="2015Q2 が重なっている"):
        source.load("gdp")


def test_gap_is_rejected(tmp_path, source):
    place(tmp_path, without_line(fixture_text(), "abs,2016-07-01,"))
    with pytest.raises(DosmFormatError, match="2016Q2 の次が 2016Q4"):
        source.load("gdp")


def test_other_first_period_is_rejected(tmp_path, source):
    place(tmp_path, without_line(fixture_text(), "abs,2015-01-01,"))
    with pytest.raises(DosmFormatError, match="最初の期が 2015Q2"):
        source.load("gdp")


def test_empty_value_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("abs,2015-04-01,293440.0", "abs,2015-04-01,", 1))
    with pytest.raises(DosmFormatError, match="2015Q2 の値「」が数値でない"):
        source.load("gdp")
