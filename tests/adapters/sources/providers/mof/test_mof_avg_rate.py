"""利率加重平均の取得先(adapters/sources/providers/mof/mof_avg_rate.py)のテスト。

見本の CSV はテストの中で作る。値は data/raw/mof_avg_rate/rate.csv の2021〜2025年度から写した。
"""

import pandas as pd
import pytest

from adapters.sources.base import Manual, RemotePdf
from adapters.sources.providers.mof.mof_avg_rate import URL, MofAvgRateFormatError, MofAvgRateSource

HEADER = "fiscal_year,rate"
ROWS = ["2021,0.78", "2022,0.76", "2023,0.77", "2024,0.83", "2025,0.98"]


@pytest.fixture
def source(tmp_path):
    (tmp_path / "mof_avg_rate").mkdir()
    return MofAvgRateSource(tmp_path)


def place(tmp_path, lines: list[str], header: str = HEADER) -> None:
    (tmp_path / "mof_avg_rate" / "rate.csv").write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")


def test_items_declare_version():
    assert MofAvgRateSource.items == {
        "zandaka05": RemotePdf(
            file="zandaka05.pdf",
            url=URL,
            version="令和7年度末まで",
            markers=("令和7年度末FY2025",),
            later_markers=("FY2026",),
        ),
        "rate": Manual(file="rate.csv", url=URL, version="令和7年度末まで"),
    }


def test_load_returns_rates_by_fiscal_year(tmp_path, source):
    place(tmp_path, ROWS)
    df = source.load("rate")
    assert df.index.equals(pd.period_range("2021", "2025", freq="Y"))
    assert df["rate"].tolist() == [0.78, 0.76, 0.77, 0.83, 0.98]
    assert df["rate"].dtype == float


def test_pdf_is_not_loaded(source):
    with pytest.raises(ValueError, match="zandaka05 は根拠として残す PDF"):
        source.load("zandaka05")


def test_other_header_is_rejected(tmp_path, source):
    place(tmp_path, ROWS, header="year,rate")
    with pytest.raises(MofAvgRateFormatError, match="列の見出し"):
        source.load("rate")


def test_gap_in_years_is_rejected(tmp_path, source):
    place(tmp_path, [ROWS[0], *ROWS[2:]])
    with pytest.raises(MofAvgRateFormatError, match="年度が途切れている\\(2021 の次が 2023\\)"):
        source.load("rate")


def test_other_version_is_rejected(tmp_path, source):
    place(tmp_path, ROWS[:-1])
    with pytest.raises(MofAvgRateFormatError, match="最後の年度が 2024 で、版\\(令和7年度末まで\\)の 2025 でない"):
        source.load("rate")


def test_non_numeric_year_is_rejected(tmp_path, source):
    place(tmp_path, ["令和3,0.78"])
    with pytest.raises(MofAvgRateFormatError, match="2 行目の年度「令和3」が数値でない"):
        source.load("rate")


@pytest.mark.parametrize("rate", ["", "0.78%"])
def test_non_numeric_rate_is_rejected(tmp_path, source, rate):
    place(tmp_path, [f"2021,{rate}"])
    with pytest.raises(MofAvgRateFormatError, match="2021 年度の利率"):
        source.load("rate")
