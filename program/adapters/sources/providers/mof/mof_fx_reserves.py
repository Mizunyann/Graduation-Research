"""財務省「外貨準備等の状況」の HTML ページ(Research-Spec.md 8章の18.)。

ネットの利払い費の③で相殺する外貨準備 F(仕様書6.5.3節)のうち「外貨」(証券と預金)の残高を読む。ページは
月末ごとに URL が違うため、版は令和8年6月末(2026Q2 末)に固定し、ページの見出しで確かめる。HTML は文字の
表なので、書き写さずに読む。

load は最初の表「Ⅰ．外貨準備及びその他外貨資産」を、見出しごとの行・元の単位(百万ドル)のまま返す。「-」は
欠損値にする。金の重量の行「（重量［百万トロイオンス］）」は、括弧を外した値(百万トロイオンス)にする。
「１．外貨」の行を選ぶのは使う側で行う。Ⅱ以降の表は使わないため読まない。
"""

from html.parser import HTMLParser

import pandas as pd

from ...base import FileSource, Remote

VERSION = "令和8年6月末"
URL = "https://www.mof.go.jp/policy/international_policy/reference/official_reserve_assets/data/0806.html"
TITLE = f"外貨準備等の状況（{VERSION}現在）"
UNIT = "（百万ドル単位）"
FIRST = "Ａ．外貨準備"
"""最初の表の1行目の見出し。"""
REQUIRED = "１．外貨"
MISSING = "-"


class MofFxReservesFormatError(ValueError):
    """保存したページが、想定した形になっていない。"""


class MofFxReservesSource(FileSource):
    """外貨準備等の状況(令和8年6月末)。"""

    name = "mof_fx_reserves"
    items = {"reserves0806": Remote(file="0806.html", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したページを読む。

        Returns:
            行は表Ⅰの見出し(「Ａ．外貨準備」「１．外貨」「(a)証券」など、表の並びのまま。空白は除く)。列は
            金額、値は百万ドルの float(金の重量の行だけ百万トロイオンス)。

        Raises:
            MofFxReservesFormatError: 見出しの年月が版と食い違う、単位が百万ドルでない、最初の表の1行目が
                「Ａ．外貨準備」でない、行が見出しと値の組でない、「１．外貨」の行がない、見出しが重なっている、
                値が数値でも「-」でもない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("utf-8"), f"{path}")


class _FirstTable(HTMLParser):
    """ページの文字(空白を除く)と、最初の表の行ごとの (欄の種類, 文字) を集める。空の欄は除く。"""

    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.rows: list[list[tuple[str, str]]] = []
        self._tables = 0
        self._row: list[tuple[str, str]] | None = None
        self._cell: list[str] | None = None
        self._kind = ""

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._tables += 1
        elif tag == "tr" and self._tables == 1:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell, self._kind = [], tag

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            text = "".join(self._cell)
            if text:
                self._row.append((self._kind, text))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        piece = "".join(data.split())
        self.text.append(piece)
        if self._cell is not None:
            self._cell.append(piece)


def parse(html: str, where: str) -> pd.DataFrame:
    """ページの HTML から、表Ⅰの見出しと金額の表を作る。"""
    parser = _FirstTable()
    parser.feed(html)
    text = "".join(parser.text)
    if TITLE not in text:
        raise MofFxReservesFormatError(f"{where} に見出し「{TITLE}」がなく、{VERSION}の版でない。")
    if UNIT not in text:
        raise MofFxReservesFormatError(f"{where} に単位「{UNIT}」がない。")
    rows = parser.rows
    if not rows or not rows[0] or rows[0][0] != ("th", FIRST):
        raise MofFxReservesFormatError(f"{where} の最初の表の1行目が「{FIRST}」でない。")

    names: list[str] = []
    values: list[float] = []
    for row in rows:
        if [kind for kind, _ in row] != ["th", "td"]:
            raise MofFxReservesFormatError(f"{where} の表Ⅰの行 {row} が、見出しと値の組でない。")
        (_, name), (_, cell) = row
        names.append(name)
        values.append(number(cell, f"{where} の {name}"))
    if REQUIRED not in names:
        raise MofFxReservesFormatError(f"{where} の表Ⅰに「{REQUIRED}」の行がない。")
    if len(names) != len(set(names)):
        raise MofFxReservesFormatError(f"{where} の表Ⅰに、同じ見出しの行が2つ以上ある。")
    return pd.DataFrame({"金額": values}, index=pd.Index(names, name="項目"))


def number(text: str, what: str) -> float:
    """「1,090,515」「-」「(27.20)」のような欄を数にする。「-」は欠損値、括弧は外す。"""
    if text == MISSING:
        return float("nan")
    try:
        return float(text.strip("()").replace(",", ""))
    except ValueError:
        raise MofFxReservesFormatError(f"{what} の値「{text}」が数値でも「{MISSING}」でもない。") from None
