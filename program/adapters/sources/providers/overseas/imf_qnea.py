"""IMF「National Economic Accounts (NEA), Quarterly Data」(QNEA)の SDMX 3.0 の API(Research-Spec.md 8章の14.)。

海外の実質GDP(仕様書6.3節)のうち、IMF から取る国(フィリピン・タイ)の系列を、
国ごとに1つのファイルで取得する。CSV で受け取るには HTTP の見出し(Accept)が要るため、何も付けないときに
返る SDMX-JSON をそのまま保存する。値は遡って直され、新しい期も足されるため、版は決めない。

- フィリピン：季節調整なし(自分でかける。2026Q1まで)
- タイ：季節調整済み(2003Q1から)

load は全期間・四半期・元の単位(自国通貨)のまま返す。
"""

import json
import re
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote

BASE_URL = "https://api.imf.org/external/sdmx/3.0/data/dataflow/IMF.STA/QNEA/+"

SERIES_DIMENSIONS = (
    "COUNTRY",
    "INDICATOR",
    "PRICE_TYPE",
    "S_ADJUSTMENT",
    "TYPE_OF_TRANSFORMATION",
    "FREQUENCY",
)
"""系列のキーの項目。この順に「.」でつなぐ。"""


@dataclass(frozen=True)
class Query:
    """国ごとの宣言。

    Attributes:
        adjustment: S_ADJUSTMENT(SA＝季節調整済み、NSA＝季節調整なし)。
        reference_year: 実質の基準年(REFERENCE_PERIOD_REPORTED)。IMF が基準年を変えたことを見つけるため。
    """

    adjustment: str
    reference_year: str

    def dimensions(self, area: str) -> dict[str, str]:
        return dict(
            zip(SERIES_DIMENSIONS, (area, "B1GQ", "Q", self.adjustment, "XDC", "Q"), strict=True)
        )


QUERIES: dict[str, Query] = {
    "PHL": Query("NSA", "2018"),
    "THA": Query("SA", "2002"),
}
"""国コード(= key) → 宣言。"""

SCALE = "0"
"""単位の倍率(10の何乗か)。"""

QUARTER = re.compile(r"^(\d{4})-Q([1-4])$")


class ImfQneaFormatError(ValueError):
    """保存した応答が、想定した形になっていない。"""


class ImfQneaSource(FileSource):
    """IMF の四半期の国民経済計算。"""

    name = "imf_qnea"
    items = {
        area: Remote(
            file=f"{area}.json", url=f"{BASE_URL}/{'.'.join(query.dimensions(area).values())}"
        )
        for area, query in QUERIES.items()
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した応答を読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")、列は国コード、値は自国通貨の float。

        Raises:
            ImfQneaFormatError: SDMX-JSON の形でない、系列が1つでない・宣言と食い違う、
                単位の倍率・基準年が宣言と食い違う、期間が読めない・途切れている、値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(json.loads(path.read_bytes().decode("utf-8")), key, f"{path}")


def parse(response: dict, area: str, where: str) -> pd.DataFrame:
    """SDMX-JSON の応答を、国コードを列とする表にする。"""
    query = QUERIES[area]
    try:
        structure = response["data"]["structures"][0]
        dataset = response["data"]["dataSets"][0]
        dimensions = structure["dimensions"]
        times = [v["value"] for v in dimensions["observation"][0]["values"]]
        series_attributes = structure["attributes"]["series"]
        series = dataset["series"]
    except (KeyError, IndexError, TypeError):
        raise ImfQneaFormatError(f"{where} は SDMX-JSON の応答の形でない。") from None

    if len(series) != 1:
        raise ImfQneaFormatError(f"{where} の系列が1つでない({len(series)} 個)。")
    found = {d["id"]: [v["id"] for v in d["values"]] for d in dimensions["series"]}
    declared = {d: [v] for d, v in query.dimensions(area).items()}
    if found != declared:
        raise ImfQneaFormatError(f"{where} の系列が宣言と食い違う(宣言：{declared}、応答：{found})。")

    (body,) = series.values()
    attributes = attribute_values(series_attributes, body.get("attributes", []))
    if attributes.get("SCALE") != SCALE:
        raise ImfQneaFormatError(
            f"{where} の単位の倍率が {attributes.get('SCALE')} で、宣言({SCALE})と食い違う。"
        )
    if attributes.get("REFERENCE_PERIOD_REPORTED") != query.reference_year:
        raise ImfQneaFormatError(
            f"{where} の実質の基準年が {attributes.get('REFERENCE_PERIOD_REPORTED')} で、"
            f"宣言({query.reference_year})と食い違う。"
        )

    values: dict[pd.Period, float] = {}
    for index, observation in body.get("observations", {}).items():
        try:
            label = times[int(index)]
        except (ValueError, IndexError):
            raise ImfQneaFormatError(f"{where} の観測の番号「{index}」が期間にない。") from None
        match = QUARTER.match(label)
        if match is None:
            raise ImfQneaFormatError(f"{where} の期間「{label}」が読めない。")
        period = pd.Period(year=int(match[1]), quarter=int(match[2]), freq="Q")
        try:
            values[period] = float(observation[0])
        except (TypeError, ValueError, IndexError):
            raise ImfQneaFormatError(f"{where} の {period} の値「{observation}」が数値でない。") from None

    if not values:
        raise ImfQneaFormatError(f"{where} に値がない。")
    periods = sorted(values)
    for before, after in zip(periods, periods[1:]):
        if after != before + 1:
            raise ImfQneaFormatError(f"{where} の期間が途切れている({before} の次が {after})。")
    return pd.DataFrame({area: [values[p] for p in periods]}, index=pd.PeriodIndex(periods, freq="Q"))


def attribute_values(declared: list[dict], positions: list) -> dict[str, str | None]:
    """系列の属性を、名前 → 値の辞書にする。

    SDMX-JSON では、属性の値は宣言の values の番号で書かれるか(SCALE など)、値そのもので書かれる
    (values のない REFERENCE_PERIOD_REPORTED など)。値そのものは、1つの値を持つリストで書かれることもある
    (WEO の PUBLICATION_DATE など)。
    """
    result: dict[str, str | None] = {}
    for attribute, position in zip(declared, positions):
        choices = attribute.get("values")
        if position is None:
            result[attribute["id"]] = None
        elif choices and isinstance(position, int):
            choice = choices[position]
            result[attribute["id"]] = choice.get("id", choice.get("value"))
        elif isinstance(position, list) and len(position) == 1 and isinstance(position[0], str):
            result[attribute["id"]] = position[0]
        else:
            result[attribute["id"]] = str(position)
    return result
