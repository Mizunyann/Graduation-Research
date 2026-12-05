"""シンガポール統計局「SingStat Table Builder」の四半期の実質GDP(Research-Spec.md 8章の14.)。

シンガポールの季節調整済みの実質GDP(2015年連鎖、百万シンガポールドル。仕様書6.3節)を、表 M015662 の API から
取得し、応答の JSON をそのまま保存する。表は産業別の行に分かれているが、読むのは GDP の行だけとする。

値は遡って直され、新しい期も足されるため、版は表の最終更新日(dataLastUpdated)に固定し、load で確かめる。
2026年8月11日の更新は2026Q2 までを含む。

load は全期間・四半期・元の単位のまま返す。研究で用いる期間に切るのは使う側。
"""

import json
import re

import pandas as pd

from ...base import FileSource, Remote

TABLE = "M015662"
URL = f"https://tablebuilder.singstat.gov.sg/api/table/tabledata/{TABLE}"
VERSION = "2026年8月11日更新"
LAST_UPDATED = "11/08/2026"
"""版に当たる dataLastUpdated の値(日/月/年)。"""
TITLE_WORDS = ("Chained (2015) Dollars", "Quarterly", "Seasonally Adjusted")
"""表題に含まれるはずの語(実質の基準年、頻度、季節調整)。"""
ROW = "GDP In Chained (2015) Dollars"
UNIT = "Million Dollars"
FIRST = pd.Period("1975Q1", "Q")
QUARTER = re.compile(r"^(\d{4}) ([1-4])Q$")


class SingstatFormatError(ValueError):
    """保存した応答が、想定した形になっていない。"""


class SingstatSource(FileSource):
    """シンガポール統計局の四半期の実質GDP。"""

    name = "singstat"
    items = {TABLE: Remote(file=f"{TABLE}.json", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存した応答を読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")、列は GDP、値は百万シンガポールドルの float。

        Raises:
            SingstatFormatError: 応答の形でない、表の番号・表題・最終更新日が宣言と食い違う、GDP の行が
                1つだけある形でない、単位が百万ドルでない、期間が読めない・重なっている・途切れている・最初の期が
                1975Q1 でない、値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(json.loads(path.read_bytes().decode("utf-8")), f"{path}")


def parse(response: dict, where: str) -> pd.DataFrame:
    """API の応答を、GDP を列とする表にする。"""
    try:
        data = response["Data"]
        table, title, updated, rows = data["id"], data["title"], data["dataLastUpdated"], data["row"]
    except (KeyError, TypeError):
        raise SingstatFormatError(f"{where} は SingStat Table Builder の応答の形でない。") from None
    if table != TABLE:
        raise SingstatFormatError(f"{where} の表が {table} で、{TABLE} でない。")
    missing = [w for w in TITLE_WORDS if w not in title]
    if missing:
        raise SingstatFormatError(f"{where} の表題「{title}」に {'、'.join(missing)} がない。")
    if updated != LAST_UPDATED:
        raise SingstatFormatError(
            f"{where} の最終更新日が {updated} で、{VERSION}({LAST_UPDATED})の版でない。"
        )

    found = [r for r in rows if r.get("rowText") == ROW]
    if len(found) != 1:
        raise SingstatFormatError(f"{where} に「{ROW}」の行が1つだけある形でない({len(found)} 行)。")
    (row,) = found
    if row.get("uoM") != UNIT:
        raise SingstatFormatError(f"{where} の「{ROW}」の単位が「{row.get('uoM')}」で、{UNIT} でない。")

    values: dict[pd.Period, float] = {}
    for column in row.get("columns", []):
        match = QUARTER.match(str(column.get("key")))
        if match is None:
            raise SingstatFormatError(f"{where} の期間「{column.get('key')}」が読めない。")
        period = pd.Period(year=int(match[1]), quarter=int(match[2]), freq="Q")
        if period in values:
            raise SingstatFormatError(f"{where} の {period} が重なっている。")
        try:
            values[period] = float(column.get("value"))
        except (TypeError, ValueError):
            raise SingstatFormatError(f"{where} の {period} の値「{column.get('value')}」が数値でない。") from None

    if not values:
        raise SingstatFormatError(f"{where} に値がない。")
    periods = sorted(values)
    if periods[0] != FIRST:
        raise SingstatFormatError(f"{where} の最初の期が {periods[0]} で、{FIRST} でない。")
    for before, after in zip(periods, periods[1:]):
        if after != before + 1:
            raise SingstatFormatError(f"{where} の期間が途切れている({before} の次が {after})。")
    return pd.DataFrame({"GDP": [values[p] for p in periods]}, index=pd.PeriodIndex(periods, freq="Q"))
