"""総務省統計局「消費者物価指数」の長期時系列データ(e-Stat のファイル。Research-Spec.md 8章の1.)。

版は2025年基準に固定する。取得するものはファイルごとに1つとし、CSV(cp932)をそのまま保存する。
ファイルは毎月、同じ ID のまま新しい月が足される。そのため最後の月は決めず、推定に用いる期間で切るのは
preprocess の側で行う。基準が変わっていないことは、2025年の平均が100になることで確かめる。

load は全期間・月次・元の単位(2025年＝100)のまま、宣言した品目の列だけを返す。
"""

import csv
import io
import re
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote

VERSION = "2025年基準"
DOWNLOAD_URL = "https://www.e-stat.go.jp/stat-search/file-download"
BASE_YEAR = 2025


@dataclass(frozen=True)
class Table:
    """ファイルごとの宣言。

    Attributes:
        stat_inf_id: e-Stat のファイルの ID。
        first: 最初の月。
        series: 類・品目符号 → 類・品目の名前。load の列はこの順に並べる。
    """

    stat_inf_id: str
    first: pd.Period
    series: dict[str, str]


TABLES: dict[str, Table] = {
    # 全国、中分類指数(1970年1月〜最新月)。2024年12月以前は2025年基準に換算した接続指数
    "cpi": Table("000040482943", pd.Period("1970-01", "M"), {"0161": "生鮮食品を除く総合"}),
    # 全国、季節調整済指数(2010年1月〜最新月)。自分でかけた季節調整の確かめに用いる(仕様書6.2節)
    "cpi_sa": Table(
        "000040482947", pd.Period("2010-01", "M"), {"0902": "生鮮食品を除く総合（季節調整済）"}
    ),
}
"""key → ファイルの宣言。"""

HEADER_ROWS = 6
"""表の見出しの行数。1行目が類・品目の名前、3行目が類・品目符号。"""

NAME_FIELD = "類・品目"
CODE_FIELD = "類・品目符号(Group/Item code)"
MONTH = re.compile(r"^(\d{4})(\d{2})$")


class EstatCpiFormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class EstatCpiSource(FileSource):
    """消費者物価指数(全国、月次)。"""

    name = "estat_cpi"
    items = {
        key: Remote(
            file=f"{key}.csv",
            url=DOWNLOAD_URL,
            params={"statInfId": table.stat_inf_id, "fileKind": "1"},
            version=VERSION,
        )
        for key, table in TABLES.items()
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            行は月次の PeriodIndex(freq="M")、列は TABLES[key].series の類・品目符号、値は float。

        Raises:
            EstatCpiFormatError: 見出しの形・類・品目の名前と符号が宣言と食い違う、月が途切れている、
                最初の月が宣言と食い違う、値が空か数値でない、2025年の平均が100でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("cp932"), key, f"{path}")


def parse(text: str, key: str, where: str) -> pd.DataFrame:
    """CSV を、TABLES[key].series の類・品目符号を列とする表にする。"""
    table = TABLES[key]
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) <= HEADER_ROWS or rows[0][0] != NAME_FIELD or rows[2][0] != CODE_FIELD:
        raise EstatCpiFormatError(f"{where} の見出しが想定した形でない。")

    names, codes = rows[0], rows[2]
    indices: list[int] = []
    for code, name in table.series.items():
        if codes.count(code) != 1:
            raise EstatCpiFormatError(f"{where} に類・品目符号 {code} の列が1つだけある形でない。")
        index = codes.index(code)
        if names[index] != name:
            raise EstatCpiFormatError(
                f"{where} の {code} の名前が宣言と食い違う(宣言：{name}、ファイル：{names[index]})。"
            )
        indices.append(index)

    periods: list[pd.Period] = []
    values: list[list[float]] = []
    for row in rows[HEADER_ROWS:]:
        match = MONTH.match(row[0])
        if match is None:
            raise EstatCpiFormatError(f"{where} の月の欄「{row[0]}」が読めない。")
        period = pd.Period(year=int(match[1]), month=int(match[2]), freq="M")
        expected = periods[-1] + 1 if periods else table.first
        if period != expected:
            where_in = f"{periods[-1]} の次の行" if periods else "最初の行"
            raise EstatCpiFormatError(f"{where} の{where_in}が {expected} でない(月の欄は「{row[0]}」)。")
        periods.append(period)
        values.append([number(row, i, f"{where} の {period} の {codes[i]}") for i in indices])

    df = pd.DataFrame(values, index=pd.PeriodIndex(periods, freq="M"), columns=list(table.series))
    base = df[df.index.year == BASE_YEAR]
    if len(base) != 12 or not (base.mean().round(1) == 100.0).all():
        raise EstatCpiFormatError(
            f"{where} の {BASE_YEAR} 年の平均が100でない({VERSION}でない)。"
        )
    return df


def number(row: list[str], index: int, what: str) -> float:
    text = row[index] if index < len(row) else ""
    try:
        return float(text)
    except ValueError:
        raise EstatCpiFormatError(f"{what} の値「{text}」が数値でない。") from None
