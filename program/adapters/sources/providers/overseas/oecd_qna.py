"""OECD「Quarterly National Accounts」(DSD_NAMAIN1@DF_QNA)の SDMX の API(Research-Spec.md 8章の14.)。

海外の実質GDP(仕様書6.3節)のうち、OECD から取る国の系列を、国ごとに1つのファイルで取得する。
SDMX の CSV をそのまま保存する。OECD は値を遡って直し、新しい期も足していくため、版は決めない。

- 米国・英国・韓国・インドネシア：季節調整済みの実質GDPの水準(連鎖、自国通貨、百万単位)
- 中国：実質の水準がないため、実質の前年同期比(GY)と季節調整済みの前期比(G1)。単位は%

load は全期間・四半期・元の単位のまま返す。中国の値から指数を組み立てるのは preprocess の側で行う。
"""

import csv
import io
import re
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote

BASE_URL = "https://sdmx.oecd.org/public/rest/data/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA"
DATAFLOW = "OECD.SDD.NAD:DSD_NAMAIN1@DF_QNA"
PARAMS = {"format": "csvfile"}

DIMENSIONS = (
    "FREQ",
    "ADJUSTMENT",
    "REF_AREA",
    "SECTOR",
    "COUNTERPART_SECTOR",
    "TRANSACTION",
    "INSTR_ASSET",
    "ACTIVITY",
    "EXPENDITURE",
    "UNIT_MEASURE",
    "PRICE_BASE",
    "TRANSFORMATION",
    "TABLE_IDENTIFIER",
)
"""系列のキーの13の項目。キーは、すべての項目を「.」でつないで書く(空の項目があると取れない)。"""


@dataclass(frozen=True)
class Query:
    """国ごとの宣言。

    Attributes:
        unit: UNIT_MEASURE。
        price: PRICE_BASE(LR＝実質の連鎖、L＝実質の伸び率)。
        transformations: TRANSFORMATION。load の列はこの順に並べる。
        unit_mult: 単位の倍率(10の何乗か)。
        ref_year: 実質の基準年。伸び率には基準年がないため None。
    """

    unit: str
    price: str
    transformations: tuple[str, ...]
    unit_mult: str
    ref_year: str | None

    def key(self, area: str) -> str:
        values = ("Q", "Y", area, "S1", "S1", "B1GQ", "_Z", "_Z", "_Z", self.unit, self.price)
        return ".".join((*values, "+".join(self.transformations), "T0102"))


LEVEL = Query("XDC", "LR", ("LA",), "6", "2020")
"""季節調整済みの実質GDPの水準(連鎖、自国通貨、百万単位)。"""

CHINA = Query("PC", "L", ("GY", "G1"), "0", None)
"""中国の実質GDPの前年同期比(GY)と季節調整済みの前期比(G1)。"""

QUERIES: dict[str, Query] = {
    # 対象の国・地域
    "USA": LEVEL,
    "GBR": LEVEL,
    "KOR": LEVEL,
    "IDN": LEVEL,
    "CHN": CHINA,
}
"""国コード(= key) → 宣言。"""

REQUIRED_FIELDS = (*DIMENSIONS, "DATAFLOW", "TIME_PERIOD", "OBS_VALUE", "REF_YEAR_PRICE", "UNIT_MULT")
QUARTER = re.compile(r"^(\d{4})-Q([1-4])$")


class OecdQnaFormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class OecdQnaSource(FileSource):
    """OECD の四半期の国民経済計算。"""

    name = "oecd_qna"
    items = {
        area: Remote(file=f"{area}.csv", url=f"{BASE_URL}/{query.key(area)}", params=PARAMS)
        for area, query in QUERIES.items()
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")で期間の順、列は QUERIES[key].transformations、
            値は元の単位の float。系列が始まる前の期は NaN。

        Raises:
            OecdQnaFormatError: 列名が足りない、系列・単位の倍率・基準年が宣言と食い違う、
                宣言した系列の値がない、期間が読めない・重なっている・途切れている、
                値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("utf-8"), key, f"{path}")


def parse(text: str, area: str, where: str) -> pd.DataFrame:
    """SDMX の CSV を、TRANSFORMATION を列とする表にする。"""
    query = QUERIES[area]
    reader = csv.DictReader(io.StringIO(text))
    missing = [f for f in REQUIRED_FIELDS if f not in (reader.fieldnames or [])]
    if missing:
        raise OecdQnaFormatError(f"{where} に列 {', '.join(missing)} がない。")

    expected = dict(zip(DIMENSIONS, query.key(area).split("."), strict=True))
    cells: dict[str, dict[pd.Period, float]] = {t: {} for t in query.transformations}
    for row in reader:
        found = {d: row[d] for d in DIMENSIONS}
        transformation = found["TRANSFORMATION"]
        if (
            not row["DATAFLOW"].startswith(DATAFLOW)
            or transformation not in cells
            or any(found[d] != expected[d] for d in DIMENSIONS if d != "TRANSFORMATION")
        ):
            key = ".".join(found.values())
            raise OecdQnaFormatError(f"{where} に宣言と食い違う系列 {key} がある。")
        if row["UNIT_MULT"] != query.unit_mult:
            raise OecdQnaFormatError(
                f"{where} の単位の倍率が {row['UNIT_MULT']} で、宣言({query.unit_mult})と食い違う。"
            )
        if query.ref_year is not None and row["REF_YEAR_PRICE"] != query.ref_year:
            raise OecdQnaFormatError(
                f"{where} の実質の基準年が {row['REF_YEAR_PRICE']} で、宣言({query.ref_year})と食い違う。"
            )
        match = QUARTER.match(row["TIME_PERIOD"])
        if match is None:
            raise OecdQnaFormatError(f"{where} の期間「{row['TIME_PERIOD']}」が読めない。")
        period = pd.Period(year=int(match[1]), quarter=int(match[2]), freq="Q")
        if period in cells[transformation]:
            raise OecdQnaFormatError(f"{where} の {transformation} の {period} が重なっている。")
        try:
            cells[transformation][period] = float(row["OBS_VALUE"])
        except ValueError:
            raise OecdQnaFormatError(
                f"{where} の {transformation} の {period} の値「{row['OBS_VALUE']}」が数値でない。"
            ) from None

    for transformation, values in cells.items():
        if not values:
            raise OecdQnaFormatError(f"{where} に {transformation} の値がない。")
        periods = sorted(values)
        for before, after in zip(periods, periods[1:]):
            if after != before + 1:
                raise OecdQnaFormatError(
                    f"{where} の {transformation} の期間が途切れている({before} の次が {after})。"
                )

    start = min(min(v) for v in cells.values())
    end = max(max(v) for v in cells.values())
    index = pd.period_range(start, end, freq="Q")
    return pd.DataFrame({t: pd.Series(cells[t], dtype=float) for t in query.transformations}).reindex(index)
