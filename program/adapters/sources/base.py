"""取得先のクラスが受け継ぐ土台(README 3章 adapters/sources/)。

取得先のクラスは、取得先の名前(name)と取得するものの一覧(items)を宣言し、取得したファイルの読み方(load)を書く。
data/raw/ への保存、取り直すかどうかの判断、取得の記録(manifest.json)は、ここで受け持つ。
"""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlencode

import pandas as pd

from application.ports import DataSource

from . import manifest, pdf
from .http import Downloader, download
from .manifest import Entry


@dataclass(frozen=True)
class Remote:
    """自動で取得するもの。

    Attributes:
        file: 保存するファイル名。
        url: 取得元の URL。
        params: 問い合わせの引数。API キーはここに書かず、FileSource.secret_params で渡す。
        version: 仕様書に書いた公表の版。版のない取得先は None。
    """

    file: str
    url: str
    params: Mapping[str, str] = field(default_factory=dict)
    version: str | None = None


@dataclass(frozen=True)
class RemotePdf(Remote):
    """自動で取得し、根拠として残すだけで load では読まない PDF。

    load で版を確かめられないため、取得したときに本文の文言で版を確かめる(pdf.py)。確かめる文言は省略できない。

    Attributes:
        markers: 仕様書の版になければならない文言(1つ以上)。
        later_markers: 後の版で加わる文言。あれば、仕様書の版より後の版を取ったとみなす。URL が変わらないまま
            中身が差し替わる資料(年度ごとに行が足される表など)で使う。
    """

    markers: tuple[str, ...] = field(kw_only=True)
    later_markers: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if not self.markers:
            raise ValueError(f"{self.file} の版を確かめる文言(markers)がない。")


@dataclass(frozen=True)
class Manual:
    """手で置くもの(自動の取得を拒むサイトの資料、資料から書き写した CSV)。

    Attributes:
        file: 置くファイル名。
        url: 取得元の URL(置かれていないときに示す)。
        version: 仕様書に書いた公表の版。
    """

    file: str
    url: str
    version: str | None = None


class FetchError(RuntimeError):
    """取得を進められない(記録とファイルが食い違う、手で置くファイルがないなど)。"""


class FileSource(DataSource):
    """data/raw/<name>/ にファイルを置く取得先の土台。

    Args:
        raw_dir: data/raw/ の絶対パス。
        downloader: ファイルを受け取る関数。テストでネットにつながない関数に差し替える。
    """

    items: ClassVar[Mapping[str, Remote | Manual]]
    """取得するもの。キーは load の key(= --refetch で指定する名前)。"""

    def __init__(self, raw_dir: Path, downloader: Downloader = download) -> None:
        self._dir = raw_dir / self.name
        self._download = downloader

    @property
    def keys(self) -> frozenset[str]:
        return frozenset(self.items)

    def secret_params(self) -> Mapping[str, str]:
        """取得のときだけ足し、記録には残さない引数(API キーなど)。"""
        return {}

    def path(self, key: str) -> Path:
        """取得したもののファイルの場所。"""
        return self._dir / self.items[key].file

    @abstractmethod
    def load(self, key: str) -> pd.DataFrame: ...

    def fetch(self, refetch: frozenset[str] = frozenset()) -> None:
        unknown = refetch - self.keys
        if unknown:
            raise ValueError(f"{self.name} に {', '.join(sorted(unknown))} はない。")
        entries = manifest.read(self._dir)
        missing: list[str] = []
        for key, item in self.items.items():
            path = self._dir / item.file
            if isinstance(item, Manual):
                if not path.exists():
                    missing.append(f"  {path}\n    取得元：{item.url}")
                    continue
                entry = self._check_manual(key, item, path, entries.get(key), key in refetch)
            else:
                entry = self._fetch_remote(key, item, path, entries.get(key), key in refetch)
            if entry is not None:
                entries[key] = entry
                manifest.write(self._dir, entries)
        if missing:
            raise FetchError(
                f"{self.name}：手で置くファイルがない。取得元から取得して次の場所に置くこと。\n"
                + "\n".join(missing)
            )

    def _check_manual(
        self, key: str, item: Manual, path: Path, old: Entry | None, refetch: bool
    ) -> Entry | None:
        sha = manifest.sha256_of(path.read_bytes())
        if old is not None and not refetch:
            if old.sha256 != sha:
                raise FetchError(
                    f"{path} が記録と違う。意図して置き直したのなら "
                    f"--refetch {self.name}:{key} で記録を更新すること。"
                )
            return None
        self._report(key, old, sha, "記録した")
        return Entry(item.file, "manual", item.url, manifest.now(), sha, item.version)

    def _fetch_remote(
        self, key: str, item: Remote, path: Path, old: Entry | None, refetch: bool
    ) -> Entry | None:
        if not refetch:
            if path.exists() and old is None:
                raise FetchError(f"{path} はあるが記録がない。どこから来たか分からないため使わない。")
            if not path.exists() and old is not None:
                raise FetchError(
                    f"{path} は記録にあるがファイルがない。git で戻すか、"
                    f"--refetch {self.name}:{key} で取り直すこと。"
                )
            if old is not None:
                if old.sha256 != manifest.sha256_of(path.read_bytes()):
                    raise FetchError(f"{path} が記録と違う。取得したファイルには手を加えないこと。")
                return None
        data = self._download(item.url, {**item.params, **self.secret_params()})
        if isinstance(item, RemotePdf):
            problems = pdf.version_problems(data, item.markers, item.later_markers)
            if problems:
                raise FetchError(
                    f"{self.name}：{key}({item.url})が仕様書の版({item.version})でない：{'、'.join(problems)}。"
                    "保存しなかった。"
                )
        manifest.write_atomic(path, data)
        sha = manifest.sha256_of(data)
        self._report(key, old, sha, "取得した")
        url = f"{item.url}?{urlencode(item.params)}" if item.params else item.url
        return Entry(item.file, "auto", url, manifest.now(), sha, item.version)

    def _report(self, key: str, old: Entry | None, sha: str, verb: str) -> None:
        if old is None:
            note = "新しく"
        elif old.sha256 == sha:
            note = "前と同じ中身を"
        else:
            note = "前と中身が変わったものを"
        print(f"[{self.name}] {key}：{note}{verb}")
