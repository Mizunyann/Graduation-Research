"""米議会予算局(CBO)「The Budget and Economic Outlook: 2026 to 2036」の経済見通しのデータ(Research-Spec.md 8章の10.)。

米国10年国債の利回りの四半期の見通し(仕様書6.3節)を読む。CBO のサイトは自動の取得を拒む(403)ため、
手で置くファイルとして扱う。版は2026年2月の見通しに固定し、1枚目のシートの説明の文で確かめる。

load は表にある全期間(2023Q1〜2036Q4)の値を、元の単位(%)のまま返す。2026Q2 の実績に合わせて
平行移動するのは scenarios の側で行う。
"""

import io
import re

import openpyxl
import pandas as pd

from ...base import FileSource, Manual

VERSION = "2026年2月"
PAGE_URL = "https://www.cbo.gov/recurring-data/51135"
FILE = "51135-2026-02-Economic-Projections.xlsx"
SHEET = "1. Quarterly"
EDITION = "February 2026 report The Budget and Economic Outlook: 2026 to 2036"
"""1行目の説明の文に含まれる、版を表す語。"""

UNITS_FIELD = "Units"
SERIES = "10-Year Treasury note"
UNIT = "Percent"
QUARTER = re.compile(r"^(\d{4})Q([1-4])$")


class CboFormatError(ValueError):
    """手で置いたファイルが、想定した形になっていない。"""


class CboSource(FileSource):
    """CBO の経済見通し。"""

    name = "cbo"
    items = {"projections": Manual(file=FILE, url=PAGE_URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """手で置いたファイルを読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")、列は「10-Year Treasury note」、値は % の float。

        Raises:
            CboFormatError: シートがない、版が2026年2月でない、列の見出しの行がない、四半期の見出しが
                読めない・途切れている、10年国債の行がない・2つ以上ある、単位が想定と食い違う、
                値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), f"{path}")


def parse(content: bytes, where: str) -> pd.DataFrame:
    """Excel のファイルから、米国10年国債の利回りの見通しの表を作る。"""
    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    if SHEET not in book.sheetnames:
        raise CboFormatError(f"{where} にシート「{SHEET}」がない。")
    rows = [list(r) for r in book[SHEET].iter_rows(values_only=True)]
    if not rows or EDITION not in text(rows[0], 0):
        raise CboFormatError(f"{where} の1行目に「{EDITION}」がなく、{VERSION}の版でない。")

    header = next((r for r in rows if text(r, 1) == UNITS_FIELD), None)
    if header is None:
        raise CboFormatError(f"{where} に列の見出し(B列が「{UNITS_FIELD}」)の行がない。")
    columns: list[tuple[int, pd.Period]] = []
    for index in range(2, len(header)):
        label = text(header, index)
        if not label:
            continue
        match = QUARTER.match(label)
        if match is None:
            raise CboFormatError(f"{where} の四半期の見出し「{label}」が読めない。")
        period = pd.Period(year=int(match[1]), quarter=int(match[2]), freq="Q")
        if columns and period != columns[-1][1] + 1:
            raise CboFormatError(f"{where} の四半期の見出しが途切れている({columns[-1][1]} の次が {period})。")
        columns.append((index, period))
    if not columns:
        raise CboFormatError(f"{where} に四半期の見出しがない。")

    found = [r for r in rows if text(r, 0) == SERIES]
    if len(found) != 1:
        raise CboFormatError(f"{where} に「{SERIES}」の行が1つだけある形でない({len(found)} 行)。")
    (row,) = found
    if text(row, 1) != UNIT:
        raise CboFormatError(f"{where} の「{SERIES}」の単位が「{text(row, 1)}」で、{UNIT} でない。")

    values: list[float] = []
    for index, period in columns:
        value = row[index] if index < len(row) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CboFormatError(f"{where} の {period} の値「{value}」が数値でない。")
        values.append(float(value))
    return pd.DataFrame({SERIES: values}, index=pd.PeriodIndex([p for _, p in columns], freq="Q"))


def text(row: list, index: int) -> str:
    value = row[index] if index < len(row) else None
    return "" if value is None else str(value).strip()
