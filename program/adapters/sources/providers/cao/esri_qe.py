"""内閣府 経済社会総合研究所「四半期別GDP速報」の CSV(Research-Spec.md 8章の12.)。

版は仕様書に書いた2026年4-6月期2次速報に固定する。取得するものは CSV ごとに1つとし、
key は内閣府のファイル名から版の番号を除いたもの(gaku-jk など)とする。CSV(cp932)をそのまま保存する。

load は全期間・元の単位のまま、使う列だけを返す。四半期の表(季節調整済みの年率)は四半期ごとに、
年度の表(名目年度の gaku-mfy。税収弾性値の推定と T/Y に用いる、仕様書7.6節)は年度ごとに返す。
年率を四半期の金額に直すのは preprocess の側で行う。
"""

import csv
import io
import re
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote

VERSION = "2026年4-6月期2次速報"
BASE_URL = "https://www.esri.cao.go.jp/jp/sna/data/data_list/sokuhou/files/2026/qe262_2/tables"
FILE_SUFFIX = "2622"
"""内閣府のファイル名の末尾に付く版の番号(2026年4-6月期の2次速報)。"""

FIRST = pd.Period("1994Q1", "Q")
LAST = pd.Period("2026Q2", "Q")
"""この版の四半期の表の最初と最後の四半期。"""
FIRST_FISCAL_YEAR = pd.Period("1994", "Y")
LAST_FISCAL_YEAR = pd.Period("2025", "Y")
"""この版の年度の表の最初と最後の年度。"""


@dataclass(frozen=True)
class Column:
    """CSV の列。名前は見出しの3行目(日本語)と6行目(英語)で確かめる。"""

    index: int
    name_j: str
    name_e: str


COLUMNS: dict[str, Column] = {
    "GDP": Column(1, "国内総生産(支出側)", "GDP(Expenditure Approach)"),
    "PublicInvestment": Column(9, "公的固定資本形成", "PublicInvestment"),
}
"""load の列名 → CSV の列。列名は見出しの英語の名前を短くしたもの。"""


@dataclass(frozen=True)
class Table:
    """CSV ごとの宣言。title と unit は見出しの1行目で確かめる。fiscal_year は年度の表かどうか。"""

    title: str
    unit: str
    columns: tuple[str, ...]
    fiscal_year: bool = False


TABLES: dict[str, Table] = {
    # 実質GDP(内生変数)
    "gaku-jk": Table("実質季節調整系列", "(単位:2020暦年連鎖価格、10億円)", ("GDP",)),
    # 名目GDP、公的固定資本形成(処置変数。名目を用いる、仕様書6.4節)
    "gaku-mk": Table("名目季節調整系列", "(単位:10億円)", ("GDP", "PublicInvestment")),
    # GDPデフレーター
    "def-qk": Table("四半期デフレーター季節調整系列", "(2020暦年＝100)", ("GDP",)),
    # 年度の名目GDP(税収弾性値の推定と T/Y、仕様書7.6節)
    "gaku-mfy": Table("名目年度", "(単位:10億円)", ("GDP",), fiscal_year=True),
}
"""key → CSV の宣言。load の列はこの順に並べる。"""

HEADER_ROWS = 7
"""表の見出しの行数。1行目が表の名前と単位、3〜7行目が列の名前。"""

PERIOD = re.compile(r"^(?:(\d{4})/)?\s*(\d{1,2})-\s*(\d{1,2})\.$")
"""四半期の表の期間の欄(「1994/ 1- 3.」。同じ年の続きの期は「4- 6.」のように年を省く)。"""
FISCAL_YEAR = re.compile(r"^(\d{4})/\s*4-\s*3\.$")
"""年度の表の期間の欄(「1994/4-3.」)。"""


class EsriQeFormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class EsriQeSource(FileSource):
    """四半期別GDP速報。"""

    name = "esri_qe"
    items = {
        key: Remote(file=f"{key}.csv", url=f"{BASE_URL}/{key}{FILE_SUFFIX}.csv", version=VERSION)
        for key in TABLES
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")。年度の表(gaku-mfy)は年度の PeriodIndex(freq="Y")。
            列は TABLES[key].columns、値は元の単位の float。

        Raises:
            EsriQeFormatError: 表の名前・単位・列の名前が宣言と食い違う、期間が読めない・途切れている、
                期間の最初と最後が版と食い違う、値が数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("cp932"), key, f"{path}")


def parse(text: str, key: str, where: str) -> pd.DataFrame:
    """CSV を、TABLES[key].columns を列とする表にする。"""
    table = TABLES[key]
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) <= HEADER_ROWS:
        raise EsriQeFormatError(f"{where} に表の本体がない。")

    first = rows[0]
    if first[0] != table.title or table.unit not in first:
        raise EsriQeFormatError(
            f"{where} の表の名前か単位が宣言と食い違う(宣言：{table.title} {table.unit}、"
            f"ファイル：{first[0]} {' '.join(f for f in first[1:] if f.startswith('('))})。"
        )
    for name in table.columns:
        column = COLUMNS[name]
        found = (cell(rows[2], column.index), cell(rows[5], column.index))
        if found != (column.name_j, column.name_e):
            raise EsriQeFormatError(
                f"{where} の {column.index + 1} 列目が {column.name_j}({column.name_e})でない"
                f"(ファイル：{found[0]}({found[1]}))。"
            )

    body = rows[HEADER_ROWS:]
    if table.fiscal_year:
        periods = fiscal_years(body, where)
        first, last, freq = FIRST_FISCAL_YEAR, LAST_FISCAL_YEAR, "Y"
    else:
        periods = quarters(body, where)
        first, last, freq = FIRST, LAST, "Q"
    if not periods or (periods[0], periods[-1]) != (first, last):
        span = f"{periods[0]}〜{periods[-1]}" if periods else "なし"
        raise EsriQeFormatError(f"{where} の期間({span})が版({VERSION}：{first}〜{last})と食い違う。")

    values = [
        [number(cell(row, COLUMNS[n].index), f"{where} の {period} の {n}") for n in table.columns]
        for row, period in zip(body, periods, strict=False)
    ]
    return pd.DataFrame(values, index=pd.PeriodIndex(periods, freq=freq), columns=list(table.columns))


def quarters(body: list[list[str]], where: str) -> list[pd.Period]:
    """四半期の表の期間の欄を、上から順に読む。注記の行に来たら止める。"""
    periods: list[pd.Period] = []
    for row in body:
        label = cell(row, 0).strip()
        match = PERIOD.match(label)
        if match is None:
            break  # 表の下の注記
        start, end = int(match[2]), int(match[3])
        if end != start + 2 or start % 3 != 1:
            raise EsriQeFormatError(f"{where} の期間の欄「{label}」が読めない。")
        quarter = (start + 2) // 3
        year = int(match[1]) if match[1] is not None else None
        if not periods:
            if year is None:
                raise EsriQeFormatError(f"{where} の最初の期間の欄「{label}」に年がない。")
            period = pd.Period(year=year, quarter=quarter, freq="Q")
        else:
            # 年は1-3月期の行にだけ書かれるため、前の行の次の四半期と、欄の月・年の有無を突き合わせる。
            # 年の書かれた行が抜けたときに、続く行を前の年のものと読み違えないようにする。
            period = periods[-1] + 1
            expected_year = period.year if period.quarter == 1 else None
            if (quarter, year) != (period.quarter, expected_year):
                raise EsriQeFormatError(
                    f"{where} の期間が途切れている({periods[-1]} の次の行が {period} でない。"
                    f"期間の欄は「{label}」)。"
                )
        periods.append(period)
    return periods


def fiscal_years(body: list[list[str]], where: str) -> list[pd.Period]:
    """年度の表の期間の欄を、上から順に読む。空の欄の行(表の終わり)に来たら止める。"""
    periods: list[pd.Period] = []
    for row in body:
        label = cell(row, 0).strip()
        if not label:
            break  # 表の終わり
        match = FISCAL_YEAR.match(label)
        if match is None:
            raise EsriQeFormatError(f"{where} の期間の欄「{label}」が読めない。")
        period = pd.Period(match[1], "Y")
        if periods and period != periods[-1] + 1:
            raise EsriQeFormatError(f"{where} の期間が途切れている({periods[-1]} の次の行が {period})。")
        periods.append(period)
    return periods


def cell(row: list[str], index: int) -> str:
    return row[index] if index < len(row) else ""


def number(text: str, what: str) -> float:
    """「"521,932.3 "」のような欄を数にする。"""
    try:
        return float(text.replace(",", "").strip())
    except ValueError:
        raise EsriQeFormatError(f"{what} の値「{text}」が数値でない。") from None
