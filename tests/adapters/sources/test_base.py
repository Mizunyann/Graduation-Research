"""取得先の土台(adapters/sources/base.py)のテスト。偽の download を使い、ネットにつながない。"""

import json
from pathlib import Path

import pandas as pd
import pytest

from adapters.sources import manifest
from adapters.sources.base import FetchError, FileSource, Manual, Remote, RemotePdf


class FakeDownloader:
    """呼ばれた引数を記録し、決まった中身を返す。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.content = b"v1"

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        return self.content


class ExampleSource(FileSource):
    name = "example"
    items = {
        "a": Remote(file="a.csv", url="https://example.com/a", params={"code": "X"}, version="第1版"),
        "b": Remote(file="b.csv", url="https://example.com/b"),
        "m": Manual(file="m.xlsx", url="https://example.com/m", version="2026年2月"),
    }

    def secret_params(self):
        return {"appId": "SECRET"}

    def load(self, key):
        return pd.DataFrame()


@pytest.fixture
def dl():
    return FakeDownloader()


@pytest.fixture
def source(tmp_path, dl):
    return ExampleSource(tmp_path, downloader=dl)


def place_manual(tmp_path, content=b"manual"):
    (tmp_path / "example").mkdir(exist_ok=True)
    (tmp_path / "example" / "m.xlsx").write_bytes(content)


def test_first_fetch_saves_files_and_manifest(tmp_path, source, dl):
    place_manual(tmp_path)
    source.fetch()
    assert (tmp_path / "example" / "a.csv").read_bytes() == b"v1"
    entries = manifest.read(tmp_path / "example")
    assert set(entries) == {"a", "b", "m"}
    assert entries["a"].how == "auto" and entries["m"].how == "manual"
    assert entries["a"].sha256 == manifest.sha256_of(b"v1")
    assert entries["a"].version == "第1版" and entries["b"].version is None
    assert entries["a"].fetched_at.endswith("+09:00")


def test_api_key_is_sent_but_not_recorded(tmp_path, source, dl):
    place_manual(tmp_path)
    source.fetch()
    assert dl.calls[0] == ("https://example.com/a", {"code": "X", "appId": "SECRET"})
    text = (tmp_path / "example" / manifest.FILE_NAME).read_text(encoding="utf-8")
    assert "SECRET" not in text
    assert json.loads(text)["a"]["url"] == "https://example.com/a?code=X"


def test_existing_files_are_not_fetched_again(tmp_path, source, dl):
    place_manual(tmp_path)
    source.fetch()
    dl.calls.clear()
    dl.content = b"v2"
    source.fetch()
    assert dl.calls == []
    assert (tmp_path / "example" / "a.csv").read_bytes() == b"v1"


def test_refetch_only_the_named_item(tmp_path, source, dl, capsys):
    place_manual(tmp_path)
    source.fetch()
    dl.calls.clear()
    dl.content = b"v2"
    source.fetch(frozenset({"a"}))
    assert [url for url, _ in dl.calls] == ["https://example.com/a"]
    assert (tmp_path / "example" / "a.csv").read_bytes() == b"v2"
    assert (tmp_path / "example" / "b.csv").read_bytes() == b"v1"
    assert manifest.read(tmp_path / "example")["a"].sha256 == manifest.sha256_of(b"v2")
    assert "前と中身が変わった" in capsys.readouterr().out


def test_unknown_refetch_key_is_an_error(source, dl):
    with pytest.raises(ValueError):
        source.fetch(frozenset({"zzz"}))
    assert dl.calls == []


def test_missing_manual_file_stops_after_auto_items(tmp_path, source, dl):
    with pytest.raises(FetchError, match="https://example.com/m"):
        source.fetch()
    # 自動のものは取得し終えてから止まる
    assert set(manifest.read(tmp_path / "example")) == {"a", "b"}


def test_changed_manual_file_needs_refetch(tmp_path, source):
    place_manual(tmp_path)
    source.fetch()
    place_manual(tmp_path, b"replaced")
    with pytest.raises(FetchError, match="--refetch example:m"):
        source.fetch()
    source.fetch(frozenset({"m"}))
    assert manifest.read(tmp_path / "example")["m"].sha256 == manifest.sha256_of(b"replaced")


def test_auto_file_without_record_is_an_error(tmp_path, source):
    (tmp_path / "example").mkdir()
    (tmp_path / "example" / "a.csv").write_bytes(b"unknown")
    with pytest.raises(FetchError, match="記録がない"):
        source.fetch()


def test_edited_auto_file_is_an_error(tmp_path, source):
    place_manual(tmp_path)
    source.fetch()
    (tmp_path / "example" / "a.csv").write_bytes(b"edited")
    with pytest.raises(FetchError, match="手を加えない"):
        source.fetch()


def test_deleted_auto_file_is_an_error(tmp_path, source):
    place_manual(tmp_path)
    source.fetch()
    (tmp_path / "example" / "a.csv").unlink()
    with pytest.raises(FetchError, match="ファイルがない"):
        source.fetch()


def test_keys(source):
    assert source.keys == frozenset({"a", "b", "m"})


PDF = (Path(__file__).parents[2] / "fixtures" / "pdf" / "zandaka04.pdf").read_bytes()
"""根拠として残す PDF の見本(財務省「普通国債の利率別現在額」令和8年3月末)。"""


def pdf_source(tmp_path, dl, markers=("（令和8年3月末）",), later_markers=()):
    class PdfSource(FileSource):
        name = "pdf_example"
        items = {
            "p": RemotePdf(
                file="p.pdf",
                url="https://example.com/p.pdf",
                version="令和8年3月末",
                markers=markers,
                later_markers=later_markers,
            )
        }

        def load(self, key):
            raise ValueError("読まない")

    dl.content = PDF
    return PdfSource(tmp_path, downloader=dl)


def test_pdf_of_the_version_is_saved(tmp_path, dl):
    pdf_source(tmp_path, dl).fetch()
    assert (tmp_path / "pdf_example" / "p.pdf").read_bytes() == PDF
    assert manifest.read(tmp_path / "pdf_example")["p"].version == "令和8年3月末"


def test_pdf_without_marker_is_not_saved(tmp_path, dl):
    source = pdf_source(tmp_path, dl, markers=("（令和9年3月末）",))
    with pytest.raises(FetchError, match="「（令和9年3月末）」がない"):
        source.fetch()
    assert not (tmp_path / "pdf_example" / "p.pdf").exists()
    assert manifest.read(tmp_path / "pdf_example") == {}


def test_pdf_with_later_marker_is_not_saved(tmp_path, dl):
    source = pdf_source(tmp_path, dl, later_markers=("利率加重平均",))
    with pytest.raises(FetchError, match="後の版で加わる「利率加重平均」がある"):
        source.fetch()
    assert not (tmp_path / "pdf_example" / "p.pdf").exists()


def test_pdf_is_checked_again_when_refetched(tmp_path, dl):
    source = pdf_source(tmp_path, dl)
    source.fetch()
    dl.content = b"<html>error</html>"
    with pytest.raises(FetchError, match="PDF として読めない"):
        source.fetch(frozenset({"p"}))
    assert (tmp_path / "pdf_example" / "p.pdf").read_bytes() == PDF


def test_pdf_without_markers_cannot_be_declared():
    with pytest.raises(ValueError, match="markers"):
        RemotePdf(file="p.pdf", url="https://example.com/p.pdf", markers=())
