"""既存の投資の枠組みの取得先(adapters/sources/providers/cas/cas_gx.py・cao/cao_taisaku.py、adapters/sources/framework_csv.py)のテスト。

見本の CSV はテストの中で作る。行は data/raw/cas_gx/framework.csv・data/raw/cao_taisaku/framework.csv から写した。
"""

import pytest

from adapters.sources.base import Manual, RemotePdf
from adapters.sources.framework_csv import FrameworkFormatError
from adapters.sources.providers.cao import cao_taisaku
from adapters.sources.providers.cao.cao_taisaku import CaoTaisakuSource
from adapters.sources.providers.cas import cas_gx
from adapters.sources.providers.cas.cas_gx import CasGxSource

HEADER = "name,amount,years,amount_page,years_page"
GX = "GX経済移行債,20,10,16,16"
AI = "AI・半導体産業基盤強化フレーム,10,7,65,39"


def make(tmp_path, cls, lines: list[str], header: str = HEADER):
    (tmp_path / cls.name).mkdir()
    (tmp_path / cls.name / "framework.csv").write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return cls(tmp_path)


def test_items_declare_versions():
    assert CasGxSource.items == {
        "kihon": RemotePdf(
            file="kihon.pdf",
            url=cas_gx.URL,
            version="2023年2月10日閣議決定",
            markers=("GX実現に向けた基本方針", "令和５年２月"),
        ),
        "framework": Manual(file="framework.csv", url=cas_gx.URL, version="2023年2月10日閣議決定"),
    }
    assert CaoTaisakuSource.items == {
        "taisaku": RemotePdf(
            file="1122_taisaku.pdf",
            url=cao_taisaku.URL,
            version="2024年11月22日閣議決定",
            markers=("令和６年11月22日閣議決定",),
        ),
        "framework": Manual(file="framework.csv", url=cao_taisaku.URL, version="2024年11月22日閣議決定"),
    }


@pytest.mark.parametrize(
    ("cls", "line", "expected"),
    [
        (CasGxSource, GX, ("GX経済移行債", 20.0, 10, 16, 16)),
        (CaoTaisakuSource, AI, ("AI・半導体産業基盤強化フレーム", 10.0, 7, 65, 39)),
    ],
)
def test_load_returns_one_row(tmp_path, cls, line, expected):
    df = make(tmp_path, cls, [line]).load("framework")
    assert list(df.columns) == ["name", "amount", "years", "amount_page", "years_page"]
    assert tuple(df.iloc[0]) == expected
    assert df["amount"].dtype == float and df["years"].dtype == int


@pytest.mark.parametrize(("cls", "key"), [(CasGxSource, "kihon"), (CaoTaisakuSource, "taisaku")])
def test_pdf_is_not_loaded(tmp_path, cls, key):
    with pytest.raises(ValueError, match=f"{key} は根拠として残す PDF"):
        make(tmp_path, cls, [GX]).load(key)


def test_other_header_is_rejected(tmp_path):
    source = make(tmp_path, CasGxSource, ["GX経済移行債,20,10,16"], header="name,amount,years,page")
    with pytest.raises(FrameworkFormatError, match="列の見出し"):
        source.load("framework")


@pytest.mark.parametrize("lines", [[], [GX, GX]])
def test_not_one_row_is_rejected(tmp_path, lines):
    source = make(tmp_path, CasGxSource, lines)
    with pytest.raises(FrameworkFormatError, match="1行でない"):
        source.load("framework")


def test_empty_name_is_rejected(tmp_path):
    source = make(tmp_path, CasGxSource, [",20,10,16,16"])
    with pytest.raises(FrameworkFormatError, match="名前が空"):
        source.load("framework")


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("GX経済移行債,20兆円,10,16,16", "amount「20兆円」"),
        ("GX経済移行債,20,10.5,16,16", "years「10.5」"),
        ("GX経済移行債,20,10,,16", "amount_page「」"),
        ("GX経済移行債,20,10,16,p.16", "years_page「p.16」"),
    ],
)
def test_non_numeric_value_is_rejected(tmp_path, line, message):
    source = make(tmp_path, CasGxSource, [line])
    with pytest.raises(FrameworkFormatError, match=message):
        source.load("framework")
