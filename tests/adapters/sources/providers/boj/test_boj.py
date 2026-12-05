"""日本銀行の取得先(adapters/sources/providers/boj/boj.py)のテスト。見本は実際の応答を短く切ったもの。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adapters.sources.providers.boj.boj import API_URL, SERIES, BojFormatError, BojSource

FIXTURE = Path(__file__).parents[4] / "fixtures" / "boj" / "FM08.csv"


@pytest.fixture
def source(tmp_path):
    (tmp_path / "boj").mkdir()
    return BojSource(tmp_path)


def place(tmp_path, text: str) -> None:
    (tmp_path / "boj" / "FM08.csv").write_bytes(text.encode("cp932"))


def fixture_text() -> str:
    return FIXTURE.read_bytes().decode("cp932")


def test_items_are_one_per_db():
    assert set(BojSource.items) == {"PF02", "FM02", "FM09", "BS01", "FM08"}
    item = BojSource.items["PF02"]
    assert item.url == API_URL and item.file == "PF02.csv" and item.version is None
    assert item.params == {
        "format": "csv",
        "lang": "jp",
        "db": "PF02",
        "code": "PFGD1,PFGD11,PFGD@01,PFGD18,PFGD19,PFGD220,PFGD221,PFGD@04",
    }
    assert BojSource.items["FM08"].params["code"] == "FXERM07,FXERM08"


def test_load_returns_monthly_wide_table(tmp_path, source):
    place(tmp_path, fixture_text())
    df = source.load("FM08")
    assert list(df.columns) == list(SERIES["FM08"])
    assert df.index.equals(pd.period_range("1992-07", "1992-09", freq="M"))
    assert df.loc[pd.Period("1992-08", "M"), "FXERM07"] == 126.34
    assert df.loc[pd.Period("1992-09", "M"), "FXERM08"] == 119.2
    # 月末の相場は1992年8月から。それより前の月は欠ける
    assert np.isnan(df.loc[pd.Period("1992-07", "M"), "FXERM08"])
    assert df.dtypes.eq(float).all()


def test_error_status_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("STATUS,200", "STATUS,400"))
    with pytest.raises(BojFormatError, match="正常に終了した応答でない"):
        source.load("FM08")


def test_partial_response_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("NEXTPOSITION,", "NEXTPOSITION,1000"))
    with pytest.raises(BojFormatError, match="途中までしか取れていない"):
        source.load("FM08")


def test_missing_series_is_rejected(tmp_path, source):
    lines = [line for line in fixture_text().splitlines() if not line.startswith("FXERM08")]
    place(tmp_path, "\n".join(lines) + "\n")
    with pytest.raises(BojFormatError, match="ない：FXERM08"):
        source.load("FM08")


def test_extra_series_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("FXERM08,", "FXERM99,"))
    with pytest.raises(BojFormatError, match="余分：FXERM99"):
        source.load("FM08")


def test_non_monthly_series_is_rejected(tmp_path, source):
    place(tmp_path, fixture_text().replace("MONTHLY", "QUARTERLY", 1))
    with pytest.raises(BojFormatError, match="FXERM07 が月次でない"):
        source.load("FM08")


def test_missing_header_is_rejected(tmp_path, source):
    place(tmp_path, "STATUS,200\nNEXTPOSITION,\n")
    with pytest.raises(BojFormatError, match="見出し"):
        source.load("FM08")
