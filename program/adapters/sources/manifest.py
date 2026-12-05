"""取得の記録(data/raw/<取得先>/manifest.json)の読み書き(README 3章 data/raw/)。

1件は、取得するもの1つ(load の key)に対応する。
git の差分が変わった行だけになるよう、key の順に並べ、日本語はそのまま書く。
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

FILE_NAME = "manifest.json"

JST = timezone(timedelta(hours=9), "JST")


@dataclass(frozen=True)
class Entry:
    """取得するもの1つの記録。

    Attributes:
        file: 取得先のディレクトリの中のファイル名。
        how: 自動で取ったものは "auto"、手で置いたものは "manual"。
        url: 取得元の URL。API キーは含めない。
        fetched_at: 取得した(手で置いたものは記録した)日時。日本時間の ISO 8601。
        sha256: ファイルの中身の sha256 のハッシュ値(16進数で64文字)。
        version: 仕様書に書いた公表の版。版のない取得先は None。
    """

    file: str
    how: Literal["auto", "manual"]
    url: str
    fetched_at: str
    sha256: str
    version: str | None


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def now() -> str:
    return datetime.now(JST).isoformat(timespec="seconds")


def read(directory: Path) -> dict[str, Entry]:
    """記録を読む。まだなければ空にする。"""
    path = directory / FILE_NAME
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {key: Entry(**value) for key, value in raw.items()}


def write(directory: Path, entries: dict[str, Entry]) -> None:
    """記録を書く。一時ファイルに書いてから名前を替え、途中で止まっても壊れないようにする。"""
    data = {key: asdict(entries[key]) for key in sorted(entries)}
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    write_atomic(directory / FILE_NAME, text.encode("utf-8"))


def write_atomic(path: Path, data: bytes) -> None:
    """一時ファイルに書いてから名前を替える。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
