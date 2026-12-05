"""財務省「一般会計税収実績」(昭和54年度以降の税収の推移。Research-Spec.md 8章の8.)。

税収弾性値の推定と、2025年度の税収対GDP比 T/Y(仕様書7.6節)に用いる、国の一般会計税収を読む。
ファイルは毎年同じ URL のまま新しい年度が足されるため、版は令和7(2025)年度の決算までの版に固定し、
表の最後の年度で確かめる。

load は一般会計税収を、全年度(1979〜2025年度)・元の単位(億円)のまま返す。年度は西暦の列から読む。
対数の差をとる、推定の期間に切る、兆円に直すのは使う側で行う。
"""

import pandas as pd
import xlrd

from ...base import FileSource, Remote

VERSION = "令和7年度決算まで"
URL = "https://www.mof.go.jp/tax_policy/summary/condition/zeisyu.xls"
TITLE = "昭和54年度以降の税収の推移"
UNIT = "（億円）"
SERIES = "一般会計税収"
FIRST = pd.Period("1979", "Y")
LAST = pd.Period("2025", "Y")

YEAR_COLUMN = 3
"""西暦の年度の列(0 から数える)。"""
VALUE_COLUMN = 4
HEADER_ROW = 3
"""「年度」「一般会計税収」などの見出しの行(0 から数える)。"""


class MofTaxFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class MofTaxSource(FileSource):
    """一般会計税収実績。"""

    name = "mof_tax"
    items = {"zeisyu": Remote(file="zeisyu.xls", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したファイルを読む。

        Returns:
            行は年度の PeriodIndex(freq="Y")で1979〜2025年度。列は 一般会計税収、値は億円の float。

        Raises:
            MofTaxFormatError: シートが1つでない、表の名前・単位・列の見出しが想定と食い違う、年度が読めない・
                途切れている・最初の年度が1979年度でない・最後の年度が2025年度でない、値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), f"{path}")


def parse(content: bytes, where: str) -> pd.DataFrame:
    """xls のファイルから、一般会計税収の表を作る。"""
    book = xlrd.open_workbook(file_contents=content)
    if book.nsheets != 1:
        raise MofTaxFormatError(f"{where} のシートが {book.nsheets} 枚で、1枚でない。")
    sheet = book.sheet_by_index(0)
    return build([sheet.row_values(r) for r in range(sheet.nrows)], where)


def build(rows: list[list], where: str) -> pd.DataFrame:
    """シートの行(xlrd の値のまま。数値は float、空の欄は "")から、一般会計税収の表を作る。"""
    if not any(text(r, 1) == TITLE for r in rows[:HEADER_ROW]):
        raise MofTaxFormatError(f"{where} に表の名前「{TITLE}」がない。")
    if not any(text(r, VALUE_COLUMN + 3) == UNIT for r in rows[:HEADER_ROW]):
        raise MofTaxFormatError(f"{where} に単位「{UNIT}」がない。")
    if len(rows) <= HEADER_ROW or text(rows[HEADER_ROW], VALUE_COLUMN) != SERIES:
        raise MofTaxFormatError(f"{where} の {HEADER_ROW + 1} 行目の {VALUE_COLUMN + 1} 列目が「{SERIES}」でない。")

    years: list[pd.Period] = []
    values: list[float] = []
    for row in rows[HEADER_ROW + 1 :]:
        year = row[YEAR_COLUMN] if YEAR_COLUMN < len(row) else ""
        if year == "":
            if text(row, VALUE_COLUMN):
                raise MofTaxFormatError(f"{where} に年度のない値の行がある。")
            continue
        if not isinstance(year, float) or not year.is_integer():
            raise MofTaxFormatError(f"{where} の年度「{year}」が読めない。")
        period = pd.Period(str(int(year)), "Y")
        if years and period != years[-1] + 1:
            raise MofTaxFormatError(f"{where} の年度が途切れている({years[-1]} の次が {period})。")
        value = row[VALUE_COLUMN]
        if not isinstance(value, float):
            raise MofTaxFormatError(f"{where} の {period} 年度の{SERIES}「{value}」が数値でない。")
        years.append(period)
        values.append(value)

    if not years or years[0] != FIRST:
        raise MofTaxFormatError(f"{where} の最初の年度が {years[0] if years else None} で、{FIRST} でない。")
    if years[-1] != LAST:
        raise MofTaxFormatError(f"{where} の最後の年度が {years[-1]} で、版({VERSION})の {LAST} でない。")
    return pd.DataFrame({SERIES: values}, index=pd.PeriodIndex(years, freq="Y"))


def text(row: list, index: int) -> str:
    """欄の文字列。空白は除く。"""
    value = row[index] if index < len(row) else ""
    return "".join(str(value).split())
