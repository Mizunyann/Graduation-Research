"""マレーシア統計局「OpenDOSM」の四半期の実質GDP(Research-Spec.md 8章の14.)。

マレーシアの季節調整済みの実質GDP(2015年価格、百万リンギット。仕様書6.3節)の CSV をそのまま保存する。
同じ中身の parquet もあるが、読むのに依存パッケージを足さずに済む CSV を取る。値は遡って直され、
新しい期も足されるため、版は決めない。公開されている系列は2015Q1からである。

load は全期間・四半期・元の単位のまま返す。
"""

import csv
import datetime as dt
import io

import pandas as pd

from ...base import FileSource, Remote

URL = "https://storage.dosm.gov.my/gdp/gdp_qtr_real_sa.csv"
FIELDS = ["series", "date", "value"]
SERIES = "abs"
"""水準の系列の名前(series の欄)。"""
FIRST = pd.Period("2015Q1", "Q")


class DosmFormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class DosmSource(FileSource):
    """マレーシア統計局の四半期の実質GDP。"""

    name = "dosm"
    items = {"gdp": Remote(file="gdp_qtr_real_sa.csv", url=URL)}

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")、列は GDP、値は百万リンギットの float。

        Raises:
            DosmFormatError: 列名が想定と食い違う、系列が水準でない、日付が読めない・四半期の初日でない、
                期間が重なっている・途切れている・最初の期が2015Q1でない、値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("utf-8"), f"{path}")


def parse(text: str, where: str) -> pd.DataFrame:
    """CSV を、GDP を列とする表にする。"""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != FIELDS:
        raise DosmFormatError(f"{where} の列名が {','.join(FIELDS)} でない(ファイル：{reader.fieldnames})。")

    values: dict[pd.Period, float] = {}
    for row in reader:
        if row["series"] != SERIES:
            raise DosmFormatError(f"{where} に水準でない系列「{row['series']}」がある。")
        try:
            date = dt.date.fromisoformat(row["date"])
        except ValueError:
            raise DosmFormatError(f"{where} の日付「{row['date']}」が読めない。") from None
        if date.day != 1 or date.month not in (1, 4, 7, 10):
            raise DosmFormatError(f"{where} の日付「{row['date']}」が四半期の初日でない。")
        period = pd.Period(date, "Q")
        if period in values:
            raise DosmFormatError(f"{where} の {period} が重なっている。")
        try:
            values[period] = float(row["value"])
        except ValueError:
            raise DosmFormatError(f"{where} の {period} の値「{row['value']}」が数値でない。") from None

    if not values:
        raise DosmFormatError(f"{where} に値がない。")
    periods = sorted(values)
    if periods[0] != FIRST:
        raise DosmFormatError(f"{where} の最初の期が {periods[0]} で、{FIRST} でない。")
    for before, after in zip(periods, periods[1:]):
        if after != before + 1:
            raise DosmFormatError(f"{where} の期間が途切れている({before} の次が {after})。")
    return pd.DataFrame({"GDP": [values[p] for p in periods]}, index=pd.PeriodIndex(periods, freq="Q"))
