"""根拠として残す PDF の版の確かめ(adapters/sources/pdf.py)のテスト。

見本は実際の PDF(tests/fixtures/pdf/zandaka04.pdf、財務省「普通国債の利率別現在額」令和8年3月末、
空のパスワードで暗号化)。
"""

from pathlib import Path

from adapters.sources import pdf

FIXTURE = Path(__file__).parents[2] / "fixtures" / "pdf" / "zandaka04.pdf"


def data() -> bytes:
    return FIXTURE.read_bytes()


def test_text_is_decrypted_and_spaces_are_removed():
    text = pdf.text_of(data())
    assert "普通国債の利率別現在額" in text
    assert "（令和8年3月末）" in text
    assert " " not in text and "\n" not in text


def test_matching_version_has_no_problems():
    assert pdf.version_problems(data(), ["（令和8年3月末）", "利率加重平均"], ["令和9年3月末"]) == []


def test_markers_are_compared_without_spaces():
    assert pdf.version_problems(data(), ["令和8年 3月末"], []) == []


def test_missing_marker_is_a_problem():
    assert pdf.version_problems(data(), ["（令和8年3月末）", "（令和9年3月末）"], []) == ["「（令和9年3月末）」がない"]


def test_later_marker_is_a_problem():
    assert pdf.version_problems(data(), ["（令和8年3月末）"], ["令和8年3月末"]) == ["後の版で加わる「令和8年3月末」がある"]


def test_not_a_pdf_is_a_problem():
    [problem] = pdf.version_problems(b"<html>error</html>", ["（令和8年3月末）"], [])
    assert problem.startswith("PDF として読めない")
