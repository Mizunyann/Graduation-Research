"""台湾 行政院主計総処「GDP by Expenditures - Seasonally Adjusted Series」(Research-Spec.md 8章の14.)。

台湾の季節調整済みの実質GDP(仕様書6.3節)を取得する。Excel のファイルをそのまま保存する。
ファイル名に公表の回の番号(「060a」)が入っており、次の公表では URL が変わるため、版はこの回に固定する。

ファイルには実績の後に主計総処の見通し(期間に「(f)」が付く行)が続くため、load では見通しを除き、
実績(改定値「(r)」と速報値「(p)」を含む)だけを返す。値は元の単位(百万台湾ドル)のまま返す。
"""

import io
import re

import openpyxl
import pandas as pd

from ...base import FileSource, Remote

VERSION = "060a"
URL = (
    "https://ws.dgbas.gov.tw/001/Upload/464/relfile/10320/2667/"
    f"webdata2008saar({VERSION}).xlsx"
)
SHEET = "GDP(Chained (2021) Dollars)SA"
TITLE_WORDS = ("Seasonally Adjusted", "Chained (2021) Dollars")
"""2行目の表の名前に含まれる語。"""
UNIT_WORD = "百萬元"
"""3行目の単位に含まれる語(百万台湾ドル)。"""

HEADER_ROWS = 9
PERIOD_COLUMN = 2
GDP_COLUMN = 3
FIRST = pd.Period("1982Q1", "Q")
PERIOD = re.compile(r"^(\d{4})Q([1-4])(\((r|p|f)\))?$")
"""期間の欄。(r)＝改定値、(p)＝速報値、(f)＝見通し。"""
FORECAST = "f"


class DgbasFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class DgbasSource(FileSource):
    """行政院主計総処の季節調整済みの GDP。"""

    name = "dgbas"
    items = {"gdp": Remote(file=f"webdata2008saar({VERSION}).xlsx", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したファイルを読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")で、1982Q1 から最後の実績まで。列は GDP、値は百万台湾ドルの float。

        Raises:
            DgbasFormatError: シートがない、表の名前・単位・列の見出しが想定と食い違う、期間が読めない・
                途切れている、見通しの後に実績がある、実績の値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), f"{path}")


def parse(content: bytes, where: str) -> pd.DataFrame:
    """Excel のファイルから、実質GDP の実績の表を作る。"""
    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    if SHEET not in book.sheetnames:
        raise DgbasFormatError(f"{where} にシート「{SHEET}」がない。")
    rows = [list(r) for r in book[SHEET].iter_rows(values_only=True)]
    if len(rows) <= HEADER_ROWS:
        raise DgbasFormatError(f"{where} の「{SHEET}」に表の本体がない。")

    title, unit, header = text(rows[1], 0), text(rows[2], 0), text(rows[3], GDP_COLUMN)
    if not all(word in title for word in TITLE_WORDS):
        raise DgbasFormatError(f"{where} の表の名前「{title}」が季節調整済みの実質GDPでない。")
    if UNIT_WORD not in unit:
        raise DgbasFormatError(f"{where} の単位「{unit}」が百万台湾ドルでない。")
    if header != "GDP":
        raise DgbasFormatError(f"{where} の {GDP_COLUMN + 1} 列目の見出しが GDP でない(ファイル：{header})。")

    periods: list[pd.Period] = []
    values: list[float] = []
    forecast: pd.Period | None = None
    for row in rows[HEADER_ROWS:]:
        label = text(row, PERIOD_COLUMN)
        if not label:
            continue  # 表の下の空の行と注記
        match = PERIOD.match(label)
        if match is None:
            raise DgbasFormatError(f"{where} の期間の欄「{label}」が読めない。")
        period = pd.Period(year=int(match[1]), quarter=int(match[2]), freq="Q")
        last = forecast or (periods[-1] if periods else None)
        expected = last + 1 if last is not None else FIRST
        if period != expected:
            raise DgbasFormatError(f"{where} の期間が {expected} の行で {period} になっている。")
        if match[4] == FORECAST:
            forecast = period
            continue
        if forecast is not None:
            raise DgbasFormatError(f"{where} の見通しの {forecast} の後に、実績の {period} がある。")
        value = row[GDP_COLUMN] if GDP_COLUMN < len(row) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DgbasFormatError(f"{where} の {period} の値「{value}」が数値でない。")
        periods.append(period)
        values.append(float(value))

    if not periods:
        raise DgbasFormatError(f"{where} に実績の値がない。")
    return pd.DataFrame({"GDP": values}, index=pd.PeriodIndex(periods, freq="Q"))


def text(row: list, index: int) -> str:
    value = row[index] if index < len(row) else None
    return "" if value is None else str(value).strip()
