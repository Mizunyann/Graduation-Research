"""官民投資ロードマップの取得先(adapters/sources/providers/cas/roadmap.py)のテスト。

見本の CSV はテストの中で作る。行は data/raw/roadmap/investment.csv から写した(額のある行、2つの分野に
出てくる製品・技術の2行、額のない行)。
"""

import pandas as pd
import pytest

from adapters.sources.base import Manual, RemotePdf
from adapters.sources.providers.cas.roadmap import ROADMAP_URL, RoadmapFormatError, RoadmapSource

HEADER = "field,name,amount,end_fiscal_year,page"
ROWS = [
    "AI・半導体,フィジカルAI(特にAIロボット),10.5,2040,7",
    "防衛産業,艦艇,,,87",
    "マテリアル(重要鉱物・部素材),グリーン鉄,4.2,2040,162",
    "資源・エネルギー安全保障・GX,グリーン鉄,4.2,2040,232",
    "防災・国土強靱化,防災技術,2.6,2030,262",
]


@pytest.fixture
def source(tmp_path):
    (tmp_path / "roadmap").mkdir()
    return RoadmapSource(tmp_path)


def place(tmp_path, lines: list[str], header: str = HEADER) -> None:
    (tmp_path / "roadmap" / "investment.csv").write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")


def test_items_declare_versions():
    items = RoadmapSource.items
    assert set(items) == {"rm2026", "investment"}
    assert items["rm2026"] == RemotePdf(
        file="rm2026.pdf",
        url=ROADMAP_URL,
        version="2026年7月21日",
        markers=("官民投資ロードマップ", "2026年7月21日"),
    )
    assert items["investment"] == Manual(file="investment.csv", url=ROADMAP_URL, version="2026年7月21日")


def test_load_returns_rows_as_written(tmp_path, source):
    place(tmp_path, ROWS)
    df = source.load("investment")
    assert list(df.columns) == ["field", "name", "amount", "end_fiscal_year", "page"]
    assert df["name"].tolist() == ["フィジカルAI(特にAIロボット)", "艦艇", "グリーン鉄", "グリーン鉄", "防災技術"]
    assert df.loc[0, "amount"] == 10.5 and df.loc[0, "end_fiscal_year"] == 2040 and df.loc[0, "page"] == 7
    assert df.loc[4, "end_fiscal_year"] == 2030
    assert df["amount"].dtype == float and df["end_fiscal_year"].dtype == "Int64"


def test_item_without_amount_is_kept_with_missing_values(tmp_path, source):
    place(tmp_path, ROWS)
    row = source.load("investment").loc[1]
    assert pd.isna(row["amount"]) and pd.isna(row["end_fiscal_year"]) and row["page"] == 87


def test_pdf_is_not_loaded(source):
    with pytest.raises(ValueError, match="rm2026 は根拠として残す PDF"):
        source.load("rm2026")


def test_other_header_is_rejected(tmp_path, source):
    place(tmp_path, ROWS, header="field,name,amount,end_fiscal_year")
    with pytest.raises(RoadmapFormatError, match="列の見出し"):
        source.load("investment")


def test_same_field_and_name_twice_is_rejected(tmp_path, source):
    place(tmp_path, [*ROWS, "AI・半導体,フィジカルAI(特にAIロボット),10.5,2040,7"])
    with pytest.raises(RoadmapFormatError, match="同じ\\(分野, 名前\\)の行が2つ以上ある"):
        source.load("investment")


@pytest.mark.parametrize("row", ["防衛産業,艦艇,0.3,,87", "防衛産業,艦艇,,2040,87"])
def test_only_one_of_amount_and_year_is_rejected(tmp_path, source, row):
    place(tmp_path, [row])
    with pytest.raises(RoadmapFormatError, match="2 行目\\(防衛産業, 艦艇\\)は、額と年度の片方だけが空"):
        source.load("investment")


def test_empty_name_is_rejected(tmp_path, source):
    place(tmp_path, ["AI・半導体,,10.5,2040,7"])
    with pytest.raises(RoadmapFormatError, match="2 行目の分野か名前が空"):
        source.load("investment")


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("AI・半導体,フィジカルAI(特にAIロボット),10.5兆円,2040,7", "amount「10.5兆円」"),
        ("AI・半導体,フィジカルAI(特にAIロボット),10.5,2040年度,7", "end_fiscal_year「2040年度」"),
        ("AI・半導体,フィジカルAI(特にAIロボット),10.5,2040,p.7", "page「p.7」"),
        ("AI・半導体,フィジカルAI(特にAIロボット),10.5,2040,", "ページが空"),
    ],
)
def test_non_numeric_value_is_rejected(tmp_path, source, row, message):
    place(tmp_path, [row])
    with pytest.raises(RoadmapFormatError, match=message):
        source.load("investment")
