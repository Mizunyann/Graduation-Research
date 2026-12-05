"""財務省『国債統計年報』の第2部 国債の統計データ(Research-Spec.md 8章の16.)。

平均利率の置き換わりの速さ φ(仕様書6.5.3節)の分母に用いる、普通国債の年度末の残高と、そのうち割引国債
(無利子の分。割引短期国債)の年度末の残高を、表12「国債の利率別現在額(最近5年間)」から読む。表12は普通国債
だけの表であり、範囲が φ の定義とそろう(表9の割引短期国債の行は財投債の分を含み、2020年度末は表12の無利子と
約10.4兆円違う)。版は令和6年度版(2020〜2024年度末)に固定し、表の最後の年度で確かめる。

load は表12の「合計」と「無利子」を、5年度分・元の単位(千円)のまま返す。2025年度末は、普通国債の利率別現在額
(mof_jgb_by_rate)から読む。
"""

import io
import unicodedata

import openpyxl
import pandas as pd

from ...base import FileSource, Remote

VERSION = "令和6年度版"
URL = "https://www.mof.go.jp/jgbs/publication/annual_report/2024/2024nenpou04.xlsx"
SHEET = "12.国債の利率別現在額（最近5年間）"
"""シート名(番号の点は半角)。表の名前(TITLE)は全角の点で書かれている。"""
TITLE = "12．国債の利率別現在額（最近5年間）"
SCOPE = "内国債（普通国債）"
UNIT = "千円"
LABEL_COLUMN = 13
"""表の右半分の利率の欄(「無利子」「合計」が並ぶ列。0 から数える)。"""
VALUE_COLUMNS = range(16, 21)
"""表の右半分の、5つの年度の列。"""
ROWS = ("合計", "無利子")
REIWA = 2018
"""令和 n 年度 = 2018 + n 年度。"""
LAST = pd.Period("2024", "Y")


class MofYearbookFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class MofYearbookSource(FileSource):
    """国債統計年報の表12(普通国債の利率別現在額)。"""

    name = "mof_yearbook"
    items = {"nenpou04": Remote(file="2024nenpou04.xlsx", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したファイルを読む。

        Returns:
            行は年度の PeriodIndex(freq="Y")で2020〜2024年度末。列は 合計・無利子、値は千円の float。

        Raises:
            MofYearbookFormatError: シートがない、表の名前・範囲・単位が想定と食い違う、年度の見出しが
                読めない・途切れている・最後の年度が2024年度でない、合計・無利子の行がないか2つ以上ある、
                値が数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), f"{path}")


def parse(content: bytes, where: str) -> pd.DataFrame:
    """Excel のファイルから、表12の合計と無利子の表を作る。"""
    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    if SHEET not in book.sheetnames:
        raise MofYearbookFormatError(f"{where} にシート「{SHEET}」がない。")
    return build([list(r) for r in book[SHEET].iter_rows(values_only=True)], where)


def build(rows: list[list], where: str) -> pd.DataFrame:
    """表12の行(openpyxl の値のまま)から、合計と無利子の表を作る。"""
    if not any(normalize(TITLE) in text(r, i) for r in rows[:2] for i in range(len(r))):
        raise MofYearbookFormatError(f"{where} に表の名前「{TITLE}」がない。")
    if len(rows) < 5 or text(rows[4], 2) != normalize(SCOPE):
        raise MofYearbookFormatError(f"{where} の表の範囲が「{SCOPE}」でない。")
    if any(text(rows[4], i) != UNIT for i in VALUE_COLUMNS):
        raise MofYearbookFormatError(f"{where} の単位が {UNIT} でない。")

    years = fiscal_years([text(rows[2], i) for i in VALUE_COLUMNS], where)
    data: dict[str, list[float]] = {}
    for name in ROWS:
        found = [r for r in rows[5:] if text(r, LABEL_COLUMN) == name]
        if len(found) != 1:
            raise MofYearbookFormatError(f"{where} に「{name}」の行が1つだけある形でない({len(found)} 行)。")
        values: list[float] = []
        for index, year in zip(VALUE_COLUMNS, years, strict=True):
            value = found[0][index] if index < len(found[0]) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MofYearbookFormatError(f"{where} の {year} 年度末の{name}「{value}」が数値でない。")
            values.append(float(value))
        data[name] = values
    return pd.DataFrame(data, index=pd.PeriodIndex(years, freq="Y"))


def fiscal_years(labels: list[str], where: str) -> list[pd.Period]:
    """年度の見出し(「令和２年度」「３」「４」…)を年度にする。最初の欄だけに元号と「年度」が付く。"""
    first = labels[0]
    number = "1" if first[2:-2] == "元" else first[2:-2]
    if not (first.startswith("令和") and first.endswith("年度") and number.isdigit()):
        raise MofYearbookFormatError(f"{where} の最初の年度の見出し「{first}」が読めない。")
    numbers = [int(number)]
    for label in labels[1:]:
        if not label.isdigit():
            raise MofYearbookFormatError(f"{where} の年度の見出し「{label}」が読めない。")
        if int(label) != numbers[-1] + 1:
            raise MofYearbookFormatError(f"{where} の年度の見出しが途切れている(令和{numbers[-1]}の次が令和{label})。")
        numbers.append(int(label))
    years = [pd.Period(str(REIWA + n), "Y") for n in numbers]
    if years[-1] != LAST:
        raise MofYearbookFormatError(f"{where} の最後の年度が {years[-1]} で、版({VERSION})の {LAST} でない。")
    return years


def text(row: list, index: int) -> str:
    """欄の文字列。全角の数字などは半角にそろえ、空白は除く。"""
    value = row[index] if index < len(row) else None
    return "" if value is None else normalize(str(value))


def normalize(value: str) -> str:
    """全角の数字・括弧・点などを半角にそろえ、空白と改行を除く。"""
    return "".join(unicodedata.normalize("NFKC", value).split())
