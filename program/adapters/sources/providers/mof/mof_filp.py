"""財務省「財政融資資金現在高」の HTML ページ(Research-Spec.md 8章の17.)。

ネットの利払い費の③で相殺する財政投融資の貸付金 L(仕様書6.5.3節)を読む。ページは月末ごとに URL が違うため、
版は令和8年6月末(2026Q2 末)に固定し、ページの見出しで確かめる。HTML は文字の表なので、書き写さずに読む。

load は「資産の部」の表を、種別ごとの行・元の単位(金額は億円、割合は %)のまま返す。「－」は欠損値にする。
貸付金の行を選ぶのは使う側で行う。負債の部は使わないため読まない。
"""

from html.parser import HTMLParser

import pandas as pd

from ...base import FileSource, Remote

VERSION = "令和8年6月末"
URL = "https://www.mof.go.jp/policy/filp/reference/flf_balance/zaiyuu/zaiyuu0806.html"
TITLE = f"財政融資資金現在高（{VERSION}）"
UNIT = "(単位：億円、％)"
CAPTION = "（資産の部）"
HEADER = ["種別", "金額", "割合", "前月末現在高に対する増減(△)", "前年度末現在高に対する増減(△)"]
COLUMNS = ["金額", "割合", "前月末比", "前年度末比"]
"""load の列(HEADER の2つ目から)。"""
REQUIRED = "貸付金"
MISSING = "－"


class MofFilpFormatError(ValueError):
    """保存したページが、想定した形になっていない。"""


class MofFilpSource(FileSource):
    """財政融資資金現在高(令和8年6月末)。"""

    name = "mof_filp"
    items = {"zaiyuu0806": Remote(file="zaiyuu0806.html", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したページを読む。

        Returns:
            行は種別(現金預金、貸付金、一般会計及び特別会計貸付金 など、表の並びのまま)。列は 金額・割合・
            前月末比・前年度末比、値は億円(割合は %)の float。

        Raises:
            MofFilpFormatError: 見出しの年月が版と食い違う、単位が億円でない、資産の部の表がない、列の見出しが
                想定と食い違う、貸付金の行がない、種別が重なっている、値が数値でも「－」でもない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("utf-8"), f"{path}")


class _Tables(HTMLParser):
    """ページの文字(空白を除く)と、表ごとの見出し(caption)と行の欄を集める。"""

    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.tables: list[tuple[str, list[list[str]]]] = []
        self._caption: list[str] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append(("", []))
        elif tag == "caption":
            self._caption = []
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag == "caption" and self._caption is not None:
            caption, rows = self.tables[-1]
            self.tables[-1] = ("".join(self._caption), rows)
            self._caption = None
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append("".join(self._cell))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[-1][1].append(self._row)
            self._row = None

    def handle_data(self, data):
        piece = "".join(data.split())
        self.text.append(piece)
        if self._caption is not None:
            self._caption.append(piece)
        if self._cell is not None:
            self._cell.append(piece)


def parse(html: str, where: str) -> pd.DataFrame:
    """ページの HTML から、資産の部の表を作る。"""
    parser = _Tables()
    parser.feed(html)
    text = "".join(parser.text)
    if TITLE not in text:
        raise MofFilpFormatError(f"{where} に見出し「{TITLE}」がなく、{VERSION}の版でない。")
    if UNIT not in text:
        raise MofFilpFormatError(f"{where} に単位「{UNIT}」がない。")
    found = [rows for caption, rows in parser.tables if caption == CAPTION]
    if len(found) != 1:
        raise MofFilpFormatError(f"{where} に「{CAPTION}」の表が1つだけある形でない({len(found)} 個)。")
    rows = found[0]
    if not rows or rows[0] != HEADER:
        raise MofFilpFormatError(f"{where} の資産の部の列の見出しが {rows[0] if rows else None} で、{HEADER} でない。")

    names: list[str] = []
    values: list[list[float]] = []
    for row in rows[1:]:
        if len(row) != len(HEADER):
            raise MofFilpFormatError(f"{where} の資産の部の行 {row} の欄の数が見出しと違う。")
        names.append(row[0])
        values.append([number(cell, f"{where} の {row[0]} の {column}") for cell, column in zip(row[1:], COLUMNS)])
    if REQUIRED not in names:
        raise MofFilpFormatError(f"{where} の資産の部に「{REQUIRED}」の行がない。")
    if len(names) != len(set(names)):
        raise MofFilpFormatError(f"{where} の資産の部に、同じ種別の行が2つ以上ある。")
    return pd.DataFrame(values, index=pd.Index(names, name="種別"), columns=COLUMNS)


def number(text: str, what: str) -> float:
    """「1,193,624」「△7,393」「－」のような欄を数にする。「－」は欠損値。"""
    if text == MISSING:
        return float("nan")
    try:
        return float(text.replace(",", "").replace("△", "-"))
    except ValueError:
        raise MofFilpFormatError(f"{what} の値「{text}」が数値でも「{MISSING}」でもない。") from None
