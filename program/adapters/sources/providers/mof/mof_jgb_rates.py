"""財務省「国債金利情報」の過去の金利(Research-Spec.md 8章の6.)。

1974年9月24日から前の月の末日までの日次の CSV(cp932)をそのまま保存する。ファイルは毎月、
同じ URL のまま新しい月が足される。そのため最後の日は決めず、推定に用いる期間で切るのは preprocess の側で行う。
今月の分は別のファイル(jgbcm.csv)に分かれているが、推定に用いる期間に含まれないため取得しない。

基準日は和暦(「S49.9.24」「H6.1.4」「R8.10.30」)で書かれているため、西暦に直して読む。
load は全期間・日次・元の単位(%)のまま、使う年限の列だけを返す。値のない日(「-」)は NaN とする。
"""

import csv
import datetime as dt
import io
import re
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote

URL = "https://www.mof.go.jp/jgbs/reference/interest_rate/data/jgbcm_all.csv"
TITLE = "国債金利情報"
UNIT = "(単位 : %)"
FIRST = pd.Period("1974-09-24", "D")
"""表の最初の基準日。"""

COLUMNS: dict[str, int] = {
    # 国庫短期証券の利率を政策金利で代えてよいかの確かめ(仕様書6.5.3)
    "1年": 1,
    # 5年後に始まる10年物の金利を求める(10年物国債の金利の予測の確かめ。仕様書7.4.4節)
    "5年": 5,
    # 10年物国債の金利(目的変数)
    "10年": 10,
    # 同じく、5年後に始まる10年物の金利を求める
    "15年": 11,
}
"""load の列名(見出しの年限) → CSV の列の位置。load の列はこの順に並べる。"""

DATE_FIELD = "基準日"
MISSING = "-"


@dataclass(frozen=True)
class Era:
    """元号。offset は元号の年に足すと西暦になる数。"""

    offset: int
    first: dt.date
    last: dt.date | None


ERAS: dict[str, Era] = {
    "S": Era(1925, dt.date(1926, 12, 25), dt.date(1989, 1, 7)),
    "H": Era(1988, dt.date(1989, 1, 8), dt.date(2019, 4, 30)),
    "R": Era(2018, dt.date(2019, 5, 1), None),
}
"""元号の略号 → 元号。"""

JAPANESE_DATE = re.compile(r"^([A-Z])(\d{1,2})\.(\d{1,2})\.(\d{1,2})$")


class MofJgbRatesFormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class MofJgbRatesSource(FileSource):
    """国債金利情報。"""

    name = "mof_jgb_rates"
    items = {"jgbcm_all": Remote(file="jgbcm_all.csv", url=URL)}

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            行は日次の PeriodIndex(freq="D")、列は COLUMNS の年限、値は % の float(値のない日は NaN)。

        Raises:
            MofJgbRatesFormatError: 表の名前・単位・列の名前が想定と食い違う、基準日が読めない・
                元号の範囲から外れる・古い順に並んでいない、最初の基準日が想定と食い違う、
                値が数値でも「-」でもない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("cp932"), f"{path}")


def parse(text: str, where: str) -> pd.DataFrame:
    """CSV を、COLUMNS の年限を列とする表にする。"""
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) <= 2:
        raise MofJgbRatesFormatError(f"{where} に表の本体がない。")
    if rows[0][0] != TITLE or UNIT not in rows[0]:
        raise MofJgbRatesFormatError(
            f"{where} の表の名前か単位が想定と食い違う(ファイル：{rows[0][0]} {rows[0][-1]})。"
        )
    header = rows[1]
    expected = [(0, DATE_FIELD), *((i, name) for name, i in COLUMNS.items())]
    for index, name in expected:
        found = header[index] if index < len(header) else ""
        if found != name:
            raise MofJgbRatesFormatError(
                f"{where} の {index + 1} 列目が {name} でない(ファイル：{found})。"
            )

    periods: list[pd.Period] = []
    values: list[list[float]] = []
    for row in rows[2:]:
        period = pd.Period(to_western(row[0], where), "D")
        if periods and period <= periods[-1]:
            raise MofJgbRatesFormatError(
                f"{where} の基準日が古い順に並んでいない({periods[-1]} の次が {row[0]}＝{period})。"
            )
        if not periods and period != FIRST:
            raise MofJgbRatesFormatError(f"{where} の最初の基準日が {FIRST} でない({row[0]}＝{period})。")
        periods.append(period)
        values.append([number(row, i, f"{where} の {period} の {name}") for name, i in COLUMNS.items()])

    return pd.DataFrame(values, index=pd.PeriodIndex(periods, freq="D"), columns=list(COLUMNS))


def to_western(text: str, where: str) -> dt.date:
    """和暦の基準日(「H31.4.26」など)を西暦の日付にする。"""
    match = JAPANESE_DATE.match(text.strip())
    if match is None or match[1] not in ERAS:
        raise MofJgbRatesFormatError(f"{where} の基準日「{text}」が読めない。")
    era = ERAS[match[1]]
    try:
        date = dt.date(era.offset + int(match[2]), int(match[3]), int(match[4]))
    except ValueError:
        raise MofJgbRatesFormatError(f"{where} の基準日「{text}」が日付として正しくない。") from None
    if date < era.first or (era.last is not None and date > era.last):
        raise MofJgbRatesFormatError(f"{where} の基準日「{text}」({date})が元号の範囲から外れる。")
    return date


def number(row: list[str], index: int, what: str) -> float:
    text = row[index].strip() if index < len(row) else ""
    if text == MISSING:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        raise MofJgbRatesFormatError(f"{what} の値「{text}」が数値でも「{MISSING}」でもない。") from None
