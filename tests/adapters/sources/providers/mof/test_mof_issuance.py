"""国債発行計画の取得先(adapters/sources/providers/mof/mof_issuance.py)のテスト。

見本の CSV はテストの中で作る。行は data/raw/mof_issuance/refunding.csv から写した。
"""

import pandas as pd
import pytest

from adapters.sources.base import Manual, RemotePdf
from adapters.sources.providers.mof.mof_issuance import BASE_URL, HISTORY_URL, MofIssuanceFormatError, MofIssuanceSource

HEADER = "fiscal_year,refunding,source"
ROWS = [
    "2021,1436633,fy2021/issuanceplan211126.pdf 令和3年度 補正後",
    "2022,1484872,fy2022/issuanceplan221108.pdf 令和4年度 2次補正後",
    "2023,1550902,fy2024/issuanceplan231222.pdf 令和5年度 12月変更後",
    "2024,1341814,fy2024/issuanceplan241129.pdf 令和6年度 補正後",
    "2025,1347243,fy2025/issuanceplan251128.pdf 令和7年度 補正後",
    "2026,1357586,fy2026/issuanceplan260603.pdf 令和8年度 補正後",
]


@pytest.fixture
def source(tmp_path):
    (tmp_path / "mof_issuance").mkdir()
    return MofIssuanceSource(tmp_path)


def place(tmp_path, lines: list[str], header: str = HEADER) -> None:
    path = tmp_path / "mof_issuance" / "refunding.csv"
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")


def test_items_are_one_pdf_per_fiscal_year_and_the_csv():
    items = MofIssuanceSource.items
    assert set(items) == {"fy2021", "fy2022", "fy2023", "fy2024", "fy2025", "fy2026", "refunding"}
    # 2023年度の最終の版は、令和6年度の当初の PDF の中にある
    assert items["fy2023"] == RemotePdf(
        file="issuanceplan231222.pdf",
        url=f"{BASE_URL}/fy2024/issuanceplan231222.pdf",
        version="令和5年度12月変更後",
        markers=("令和６年度国債発行予定額", "12月変更後"),
    )
    assert items["refunding"] == Manual(file="refunding.csv", url=HISTORY_URL, version="各年度の最終の版")
    files = [item.file for item in items.values()]
    assert len(files) == len(set(files))


def test_load_returns_refunding_by_fiscal_year(tmp_path, source):
    place(tmp_path, ROWS)
    df = source.load("refunding")
    assert df.index.equals(pd.period_range("2021", "2026", freq="Y"))
    assert df["借換債"].tolist() == [1436633, 1484872, 1550902, 1341814, 1347243, 1357586]
    assert df["借換債"].dtype == float
    assert df.loc[pd.Period("2023", "Y"), "source"] == "fy2024/issuanceplan231222.pdf 令和5年度 12月変更後"


def test_pdf_is_not_loaded(source):
    with pytest.raises(ValueError, match="fy2026 は根拠として残す PDF"):
        source.load("fy2026")


def test_other_header_is_rejected(tmp_path, source):
    place(tmp_path, ROWS, header="fiscal_year,refunding,version")
    with pytest.raises(MofIssuanceFormatError, match="列の見出し"):
        source.load("refunding")


def test_gap_in_years_is_rejected(tmp_path, source):
    place(tmp_path, [ROWS[0], *ROWS[2:]])
    with pytest.raises(MofIssuanceFormatError, match="年度が途切れている\\(2021 の次が 2023\\)"):
        source.load("refunding")


@pytest.mark.parametrize(("lines", "span"), [(ROWS[1:], "2022〜2026"), (ROWS[:-1], "2021〜2025")])
def test_other_span_is_rejected(tmp_path, source, lines, span):
    place(tmp_path, lines)
    with pytest.raises(MofIssuanceFormatError, match=f"年度\\({span}\\)が 2021〜2026 でない"):
        source.load("refunding")


def test_non_numeric_year_is_rejected(tmp_path, source):
    place(tmp_path, ["令和3,1436633,fy2021/issuanceplan211126.pdf 令和3年度 補正後"])
    with pytest.raises(MofIssuanceFormatError, match="2 行目の年度「令和3」が数値でない"):
        source.load("refunding")


@pytest.mark.parametrize("amount", ["", "143.7兆円"])
def test_non_numeric_amount_is_rejected(tmp_path, source, amount):
    place(tmp_path, [f"2021,{amount},fy2021/issuanceplan211126.pdf 令和3年度 補正後"])
    with pytest.raises(MofIssuanceFormatError, match="2021 年度の借換債"):
        source.load("refunding")


def test_empty_source_is_rejected(tmp_path, source):
    place(tmp_path, ["2021,1436633,"])
    with pytest.raises(MofIssuanceFormatError, match="2021 年度の source が空"):
        source.load("refunding")
