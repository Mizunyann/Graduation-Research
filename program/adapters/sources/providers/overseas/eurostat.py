"""EU統計局(Eurostat)「namq_10_gdp」の SDMX の API(Research-Spec.md 8章の14.)。

EU27(今の27か国。加盟の前の年も含む)と、EU の1994年を延ばす4か国(ドイツ・フランス・フィンランド・
スウェーデン)の実質GDP(連鎖、2020年基準、百万ユーロ)の、季節と曜日の調整済み(SCA)の系列を取得し、
SDMX の CSV をそのまま保存する。EU27 には季節調整だけ(SA)の系列がない。4か国も EU27 と同じ統計から取り、
どれもユーロ建てでそろえる(スウェーデンも Eurostat がユーロに直した値)。値は遡って直され、新しい期も足されるため、版は決めない。応答には更新の日時(LAST UPDATE)が
入るため、取り直すたびに中身のハッシュ値が変わる。

load は全期間・四半期・元の単位のまま返す。EU27 の1995Q1 より前を4か国の伸び率で延ばすのは、変数のプラグインの側で行う。
"""

import csv
import io
import re

import pandas as pd

from ...base import FileSource, Remote

BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/namq_10_gdp"
DATAFLOW = "ESTAT:NAMQ_10_GDP"
PARAMS = {"format": "SDMX-CSV"}



def _series(geo: str) -> dict[str, str]:
    return {"freq": "Q", "unit": "CLV20_MEUR", "s_adj": "SCA", "na_item": "B1GQ", "geo": geo}


SERIES: dict[str, dict[str, str]] = {
    "EU27": _series("EU27_2020"),
    # EU の1994年を延ばす4か国(仕様書6.3節)
    "DE": _series("DE"),
    "FR": _series("FR"),
    "FI": _series("FI"),
    "SE": _series("SE"),
}
"""key → 系列のキーの項目(この順に「.」でつなぐ)。load の列名は geo の符号。"""

FIRST: dict[str, pd.Period] = {
    "EU27": pd.Period("1995Q1", "Q"),
    "DE": pd.Period("1991Q1", "Q"),
    "FR": pd.Period("1980Q1", "Q"),
    "FI": pd.Period("1990Q1", "Q"),
    "SE": pd.Period("1993Q1", "Q"),
}
"""key → 値の最初の期(2026年11月17日に確認)。EU27 は1995Q1からで、4か国は1994年より前からある。"""

QUARTER = re.compile(r"^(\d{4})-Q([1-4])$")


class EurostatFormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class EurostatSource(FileSource):
    """Eurostat の四半期の国民経済計算。"""

    name = "eurostat"
    items = {
        key: Remote(file=f"{key}.csv", url=f"{BASE_URL}/{'.'.join(series.values())}", params=PARAMS)
        for key, series in SERIES.items()
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")、列は geo の符号、値は百万ユーロの float。

        Raises:
            EurostatFormatError: 列名が足りない、系列が宣言と食い違う、期間が読めない・重なっている・
                途切れている、最初の期が想定と食い違う、値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("utf-8"), key, f"{path}")


def parse(text: str, key: str, where: str) -> pd.DataFrame:
    """SDMX の CSV を、geo の符号を列とする表にする。"""
    series = SERIES[key]
    reader = csv.DictReader(io.StringIO(text))
    required = ("DATAFLOW", *series, "TIME_PERIOD", "OBS_VALUE")
    missing = [f for f in required if f not in (reader.fieldnames or [])]
    if missing:
        raise EurostatFormatError(f"{where} に列 {', '.join(missing)} がない。")

    values: dict[pd.Period, float] = {}
    for row in reader:
        found = {d: row[d] for d in series}
        if not row["DATAFLOW"].startswith(DATAFLOW) or found != series:
            raise EurostatFormatError(
                f"{where} に宣言と食い違う系列 {'.'.join(found.values())} がある。"
            )
        match = QUARTER.match(row["TIME_PERIOD"])
        if match is None:
            raise EurostatFormatError(f"{where} の期間「{row['TIME_PERIOD']}」が読めない。")
        period = pd.Period(year=int(match[1]), quarter=int(match[2]), freq="Q")
        if period in values:
            raise EurostatFormatError(f"{where} の {period} が重なっている。")
        try:
            values[period] = float(row["OBS_VALUE"])
        except ValueError:
            raise EurostatFormatError(
                f"{where} の {period} の値「{row['OBS_VALUE']}」が数値でない。"
            ) from None

    if not values:
        raise EurostatFormatError(f"{where} に値がない。")
    periods = sorted(values)
    if periods[0] != FIRST[key]:
        raise EurostatFormatError(f"{where} の最初の期が {periods[0]} で、{FIRST[key]} でない。")
    for before, after in zip(periods, periods[1:]):
        if after != before + 1:
            raise EurostatFormatError(f"{where} の期間が途切れている({before} の次が {after})。")

    return pd.DataFrame(
        {series["geo"]: [values[p] for p in periods]}, index=pd.PeriodIndex(periods, freq="Q")
    )
