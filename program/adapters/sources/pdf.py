"""根拠として残す PDF の版を、本文の文言で確かめる(README 3章 adapters/sources/)。

load で読まない PDF は、load の中で版を確かめられない。そこで、取得したときに本文を読み、仕様書の版にある文言が
すべてあるか、後の版で加わる文言がないかを確かめる。財務省の PDF は暗号化されている(空のパスワード)ため、
復号してから読む。
"""

import re
from collections.abc import Sequence
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SPACE = re.compile(r"\s+")


def text_of(data: bytes) -> str:
    """PDF の全ページの本文を、空白と改行を除いてつなげて返す。

    PDF から抜き出した本文は、文字の間に空白や改行が入ることがある(「令 和 ６ 年」など)ため、除いてから比べる。
    """
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        reader.decrypt("")
    return SPACE.sub("", "".join(page.extract_text() or "" for page in reader.pages))


def version_problems(data: bytes, markers: Sequence[str], later_markers: Sequence[str]) -> list[str]:
    """PDF が仕様書の版でないと分かる点を返す。版が合っていれば空のリスト。

    Args:
        data: PDF のバイト列。
        markers: 仕様書の版になければならない文言。どれか1つでもなければ、版が違う。
        later_markers: 後の版で加わる文言。どれか1つでもあれば、仕様書の版より後の版である。

    PDF として読めない(エラーのページの HTML が返ったなど)ときも、そのことを返す。
    """
    try:
        text = text_of(data)
    except PyPdfError as e:
        return [f"PDF として読めない({e})"]
    problems = [f"「{m}」がない" for m in markers if SPACE.sub("", m) not in text]
    problems += [f"後の版で加わる「{m}」がある" for m in later_markers if SPACE.sub("", m) in text]
    return problems
