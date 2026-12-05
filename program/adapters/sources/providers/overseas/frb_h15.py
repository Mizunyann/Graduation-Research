"""米連邦準備制度理事会(FRB)「H.15 Selected Interest Rates」のデータダウンロード(Research-Spec.md 8章の7.)。

満期一定の国債利回りの11系列(1か月〜30年、日次)をまとめた CSV をそのまま保存し、10年の系列だけを読む
(FRED の DGS10 と同じ値)。ファイルは営業日ごとに新しい日が足される。そのため最後の日は決めず、
推定に用いる期間で切るのは preprocess の側で行う。

load は全期間・日次・元の単位(年率の%)のまま返す。値のない日(祝日など、「ND」)は NaN とする。
"""

import csv
import datetime as dt
import io
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote

URL = "https://www.federalreserve.gov/datadownload/Output.aspx"
PARAMS = {
    "rel": "H15",
    "series": "bf17364827e38702b42a58cf8eaa3f78",
    "filetype": "csv",
    "label": "include",
    "layout": "seriescolumn",
    "type": "package",
}
"""満期一定の国債利回りの11系列をまとめて受け取る引数。"""

FIRST = pd.Period("1962-01-02", "D")
"""表の最初の日。"""


@dataclass(frozen=True)
class Series:
    """読む系列。見出しの説明・単位・倍率で確かめる。"""

    description: str
    unit: str
    multiplier: str


SERIES: dict[str, Series] = {
    "RIFLGFCY10_N.B": Series(
        "Market yield on U.S. Treasury securities at 10-year  constant maturity, "
        "quoted on investment basis",
        "Percent:_Per_Year",
        "1",
    ),
}
"""系列の識別子 → 系列。load の列はこの順に並べる。"""

HEADER_FIELDS = (
    "Series Description",
    "Unit:",
    "Multiplier:",
    "Currency:",
    "Unique Identifier:",
    "Time Period",
)
"""見出しの6行の最初の欄。"""

MISSING = "ND"


class FrbH15FormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class FrbH15Source(FileSource):
    """H.15 の満期一定の国債利回り。"""

    name = "frb_h15"
    items = {"ust10y": Remote(file="H15.csv", url=URL, params=PARAMS)}

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            行は日次の PeriodIndex(freq="D")、列は SERIES の識別子、値は % の float(値のない日は NaN)。

        Raises:
            FrbH15FormatError: 見出しの形が想定と食い違う、系列がない・説明・単位・倍率が宣言と食い違う、
                日付が読めない・古い順に並んでいない、最初の日が想定と食い違う、
                値が数値でも「ND」でもない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("utf-8"), f"{path}")


def parse(text: str, where: str) -> pd.DataFrame:
    """CSV を、SERIES の識別子を列とする表にする。"""
    rows = list(csv.reader(io.StringIO(text)))
    header_rows = len(HEADER_FIELDS)
    if len(rows) <= header_rows or tuple(r[0] for r in rows[:header_rows]) != HEADER_FIELDS:
        raise FrbH15FormatError(f"{where} の見出しが想定した形でない。")
    descriptions, units, multipliers, _, _, codes = rows[:header_rows]

    indices: list[int] = []
    for code, series in SERIES.items():
        if codes.count(code) != 1:
            raise FrbH15FormatError(f"{where} に系列 {code} の列が1つだけある形でない。")
        index = codes.index(code)
        found = Series(descriptions[index], units[index], multipliers[index])
        if found != series:
            raise FrbH15FormatError(f"{where} の {code} が宣言と食い違う(宣言：{series}、ファイル：{found})。")
        indices.append(index)

    periods: list[pd.Period] = []
    values: list[list[float]] = []
    for row in rows[header_rows:]:
        try:
            period = pd.Period(dt.date.fromisoformat(row[0]), "D")
        except ValueError:
            raise FrbH15FormatError(f"{where} の日付「{row[0]}」が読めない。") from None
        if periods and period <= periods[-1]:
            raise FrbH15FormatError(f"{where} の日付が古い順に並んでいない({periods[-1]} の次が {period})。")
        if not periods and period != FIRST:
            raise FrbH15FormatError(f"{where} の最初の日が {FIRST} でない({period})。")
        periods.append(period)
        values.append([number(row, i, f"{where} の {period} の {codes[i]}") for i in indices])

    return pd.DataFrame(values, index=pd.PeriodIndex(periods, freq="D"), columns=list(SERIES))


def number(row: list[str], index: int, what: str) -> float:
    text = row[index] if index < len(row) else ""
    if text == MISSING:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        raise FrbH15FormatError(f"{what} の値「{text}」が数値でも「{MISSING}」でもない。") from None
