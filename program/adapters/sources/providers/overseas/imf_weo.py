"""IMF「世界経済見通し(WEO)」のデータベースの SDMX 3.0 の API(Research-Spec.md 8章の9.)。

未来の外生変数(仕様書6.3節)に用いる、国・地域ごとの実質GDP成長率と原油価格の前提(APSP)の見通しを
取得する。属性をすべて付けた SDMX-JSON をそのまま保存する。版は仕様書に書いた2026年10月版に固定し、
データセットの公表日(PUBLICATION_DATE)で確かめる。

load は1980年から見通しの最後の年(2031年)までの年次の値を、元の単位(%、ドル/バレル)のまま返す。
"""

import json
import re
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote
from .imf_qnea import attribute_values

BASE_URL = "https://api.imf.org/external/sdmx/3.0/data/dataflow/IMF.RES/WEO/+"
PARAMS = {"attributes": "all"}
VERSION = "2026年10月版"
PUBLICATION_DATE = "2026-10-13T02:00:00Z"
"""2026年10月版のデータセットの公表日。"""
LAST = pd.Period("2031", "Y")
"""見通しの最後の年(仕様書6.3節)。"""
SCALE = "0"


@dataclass(frozen=True)
class Query:
    """取得するものの宣言。

    Attributes:
        countries: COUNTRY の符号。load の列はこの順に並べる。
        indicator: INDICATOR の符号。
        unit: 単位(UNIT)。
    """

    countries: tuple[str, ...]
    indicator: str
    unit: str

    def key(self) -> str:
        return f"{'+'.join(self.countries)}.{self.indicator}.A"


QUERIES: dict[str, Query] = {
    # 対象の国・地域の実質GDP成長率(G998 は EU)
    "gdp": Query(
        ("USA", "CHN", "G998", "GBR", "KOR", "TWN", "THA", "SGP", "MYS", "VNM", "IDN", "PHL"),
        "NGDP_RPCH",
        "PT",
    ),
    # 原油価格の前提(APSP、ドル/バレル)
    "apsp": Query(("G001",), "POILAPSP", "USD_BBL"),
}
"""key → 宣言。"""

YEAR = re.compile(r"^\d{4}$")


class ImfWeoFormatError(ValueError):
    """保存した応答が、想定した形になっていない。"""


class ImfWeoSource(FileSource):
    """IMF の世界経済見通し。"""

    name = "imf_weo"
    items = {
        key: Remote(file=f"{key}.json", url=f"{BASE_URL}/{query.key()}", params=PARAMS, version=VERSION)
        for key, query in QUERIES.items()
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した応答を読む。

        Returns:
            行は年の PeriodIndex(freq="Y")で、最後の年は2031年。列は gdp では国・地域の符号、
            apsp では POILAPSP。値は元の単位の float。

        Raises:
            ImfWeoFormatError: SDMX-JSON の形でない、系列が宣言と食い違う、公表日が2026年10月版でない、
                単位・倍率が宣言と食い違う、年が読めない・途切れている・最後の年が2031年でない、
                値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(json.loads(path.read_bytes().decode("utf-8")), key, f"{path}")


def parse(response: dict, key: str, where: str) -> pd.DataFrame:
    """SDMX-JSON の応答を、系列ごとの列の表にする。"""
    query = QUERIES[key]
    try:
        structure = response["data"]["structures"][0]
        dataset = response["data"]["dataSets"][0]
        dimensions = structure["dimensions"]
        attributes = structure["attributes"]
        times = [v["value"] for v in dimensions["observation"][0]["values"]]
        found = {d["id"]: [v["id"] for v in d["values"]] for d in dimensions["series"]}
        series = dataset["series"]
    except (KeyError, IndexError, TypeError):
        raise ImfWeoFormatError(f"{where} は SDMX-JSON の応答の形でない。") from None

    expected = {"COUNTRY": sorted(query.countries), "INDICATOR": [query.indicator], "FREQUENCY": ["A"]}
    if {k: sorted(v) for k, v in found.items()} != expected:
        raise ImfWeoFormatError(f"{where} の系列が宣言と食い違う(宣言：{expected}、応答：{found})。")

    published = attribute_values(attributes.get("dataSet", []), dataset.get("attributes") or [])
    if published.get("PUBLICATION_DATE") != PUBLICATION_DATE:
        raise ImfWeoFormatError(
            f"{where} の公表日が {published.get('PUBLICATION_DATE')} で、{VERSION}({PUBLICATION_DATE})でない。"
        )
    groups = list((dataset.get("dimensionGroupAttributes") or {}).values())
    units = {attribute_values(attributes.get("dimensionGroup", []), g).get("UNIT") for g in groups}
    if units != {query.unit}:
        raise ImfWeoFormatError(f"{where} の単位が {units} で、宣言({query.unit})と食い違う。")

    columns: dict[str, dict[pd.Period, float]] = {}
    for position, body in series.items():
        country = found["COUNTRY"][int(position.split(":")[0])]
        scale = attribute_values(attributes.get("series", []), body.get("attributes", [])).get("SCALE")
        if scale != SCALE:
            raise ImfWeoFormatError(f"{where} の {country} の単位の倍率が {scale} で、{SCALE} でない。")
        columns[country] = observations(body.get("observations", {}), times, f"{where} の {country}")

    missing = [c for c in query.countries if c not in columns]
    if missing:
        raise ImfWeoFormatError(f"{where} に {', '.join(missing)} の系列がない。")
    names = list(query.countries) if key == "gdp" else [query.indicator]
    frame = pd.DataFrame({n: pd.Series(columns[c], dtype=float) for n, c in zip(names, query.countries)})
    frame.index = pd.PeriodIndex(frame.index, freq="Y")
    return frame.sort_index()


def observations(values: dict, times: list[str], what: str) -> dict[pd.Period, float]:
    """1つの系列の観測を、年 → 値の辞書にする。年は途切れず、最後は2031年でなければならない。"""
    result: dict[pd.Period, float] = {}
    for index, observation in values.items():
        try:
            label = times[int(index)]
        except (ValueError, IndexError):
            raise ImfWeoFormatError(f"{what} の観測の番号「{index}」が年にない。") from None
        if YEAR.match(label) is None:
            raise ImfWeoFormatError(f"{what} の年「{label}」が読めない。")
        year = pd.Period(label, "Y")
        try:
            result[year] = float(observation[0])
        except (TypeError, ValueError, IndexError):
            raise ImfWeoFormatError(f"{what} の {year} の値「{observation}」が数値でない。") from None
    if not result:
        raise ImfWeoFormatError(f"{what} に値がない。")
    years = sorted(result)
    for before, after in zip(years, years[1:]):
        if after != before + 1:
            raise ImfWeoFormatError(f"{what} の年が途切れている({before} の次が {after})。")
    if years[-1] != LAST:
        raise ImfWeoFormatError(f"{what} の最後の年が {years[-1]} で、{LAST} でない。")
    return result
