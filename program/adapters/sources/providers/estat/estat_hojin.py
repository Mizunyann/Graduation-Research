"""財務省「法人企業統計調査(四半期別)」の時系列データ(e-Stat の API。Research-Spec.md 8章の3.)。

金融業、保険業以外の業種の原数値の表から、全規模の設備投資(ソフトウェアを含むものと除くもの)を、
中間因子に用いる業種について取得する。API の応答(JSON)をそのまま保存する。
応答には取得した日時が入るため、取り直すたびに中身のハッシュ値が変わる。

ソフトウェアを除くものは、2001年7〜9月期の段差をつなぐ比率に用いる(仕様書6.2節の中間因子の前処理の2.)。
load は全期間・四半期・元の単位(百万円)のまま返す。業種の合算や段差のつなぎは preprocess の側で行う。
"""

import json
import re
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ...base import FetchError, FileSource, Remote
from ...http import Downloader, download

API_URL = "https://api.e-stat.go.jp/rest/3.0/app/json/getStatsData"
STATS_DATA_ID = "0003060191"
TITLE = "時系列データ 金融業、保険業以外の業種(原数値)"
UNIT = "百万円"

ITEMS: dict[str, str] = {
    "040": "設備投資(当期末新設固定資産合計)",
    "225": "ソフトウェアを除く設備投資(当期末新設固定資産)",
}
"""調査項目の符号 → 名前。040 は2001年7〜9月期からソフトウェアを含む。"""

INDUSTRIES: dict[str, str] = {
    "115": "化学工業",
    "119": "非鉄金属製造業",
    "154": "はん用機械器具製造業",
    "121": "生産用機械器具製造業",
    "124": "業務用機械器具製造業",
    "122": "電気機械器具製造業",
    "145": "情報通信機械器具製造業",
    "125": "その他の輸送用機械器具製造業",
    "135": "電気業",
    "142": "情報通信業",
    "133": "その他の運輸業",
}
"""業種の符号 → 名前。はん用は対象の業種ではなく、2009年の分類の改定の前後をつなぐのに用いる(仕様書6.2節)。

生産用(121)は2009年1〜3月期まで旧一般機械、業務用(124)は旧精密機械の値が入る。
情報通信業(142)は2004年1〜3月期まで旧放送業、その他の運輸業(133)は旧その他の運輸・通信業の値が入る。
"""

SIZE = ("26", "全規模")
"""規模の符号と名前。"""

TIME = re.compile(r"^(\d{4})([1-4])$")
"""時点の符号(「20262」＝2026年4〜6月期)。"""


class EstatHojinFormatError(ValueError):
    """保存した応答が、想定した形になっていない。"""


class EstatHojinSource(FileSource):
    """法人企業統計調査(四半期別)。

    Args:
        raw_dir: data/raw/ の絶対パス。
        app_id: e-Stat API のアプリケーション ID。取得のときだけ使い、記録には残さない。
            保存した応答を読むだけなら要らない。
        downloader: ファイルを受け取る関数。
    """

    name = "estat_hojin"
    items = {
        "capex": Remote(
            file="capex.json",
            url=API_URL,
            params={
                "statsDataId": STATS_DATA_ID,
                "cdCat01": ",".join(ITEMS),
                "cdCat02": ",".join(INDUSTRIES),
                "cdCat03": SIZE[0],
            },
        )
    }

    def __init__(
        self, raw_dir: Path, app_id: str | None = None, downloader: Downloader = download
    ) -> None:
        super().__init__(raw_dir, downloader)
        self._app_id = app_id

    def secret_params(self) -> Mapping[str, str]:
        if not self._app_id:
            raise FetchError(
                "e-Stat API のアプリケーション ID がない。リポジトリの根の .env に ESTAT_APP_ID を書くこと。"
            )
        return {"appId": self._app_id}

    def load(self, key: str) -> pd.DataFrame:
        """保存した応答を読む。

        Returns:
            行は四半期の PeriodIndex(freq="Q")、列は (調査項目の符号, 業種の符号) の MultiIndex
            (ITEMS と INDUSTRIES の順)、値は百万円の float。業種ができる前の期は NaN。

        Raises:
            EstatHojinFormatError: 応答が正常の終了でない、続きがある(途中までしか取れていない)、
                表・調査項目・業種・規模・単位が宣言と食い違う、値が数値でない、期間が途切れている場合。
        """
        path = self.path(key)
        return parse(json.loads(path.read_bytes().decode("utf-8")), f"{path}")


def parse(response: dict, where: str) -> pd.DataFrame:
    """API の応答を、(調査項目, 業種) を列とする表にする。"""
    try:
        body = response["GET_STATS_DATA"]
        result = body["RESULT"]
    except (KeyError, TypeError):
        raise EstatHojinFormatError(f"{where} は getStatsData の応答でない。") from None
    if result.get("STATUS") != 0:
        raise EstatHojinFormatError(
            f"{where} は正常に終了した応答でない：{result.get('STATUS')} {result.get('ERROR_MSG')}"
        )
    data = body["STATISTICAL_DATA"]
    if "NEXT_KEY" in data["RESULT_INF"]:
        raise EstatHojinFormatError(f"{where} には続きがあり、途中までしか取れていない。")
    title = data["TABLE_INF"]["TITLE"]["$"]
    if data["TABLE_INF"]["@id"] != STATS_DATA_ID or title != TITLE:
        raise EstatHojinFormatError(f"{where} の表が宣言と食い違う({data['TABLE_INF']['@id']} {title})。")

    classes = {c["@id"]: as_list(c["CLASS"]) for c in data["CLASS_INF"]["CLASS_OBJ"]}
    check_names(classes.get("cat01", []), ITEMS, "調査項目", where)
    check_names(classes.get("cat02", []), INDUSTRIES, "業種", where)
    check_names(classes.get("cat03", []), dict([SIZE]), "規模", where)

    cells: dict[tuple[str, str], dict[pd.Period, float]] = {}
    for value in as_list(data["DATA_INF"]["VALUE"]):
        column = (value["@cat01"], value["@cat02"])
        if value["@cat03"] != SIZE[0] or value.get("@unit") != UNIT:
            raise EstatHojinFormatError(f"{where} に規模か単位の食い違う値がある({value})。")
        match = TIME.match(value["@time"])
        if match is None:
            raise EstatHojinFormatError(f"{where} の時点の符号「{value['@time']}」が読めない。")
        period = pd.Period(year=int(match[1]), quarter=int(match[2]), freq="Q")
        try:
            number = float(value["$"])
        except ValueError:
            raise EstatHojinFormatError(
                f"{where} の {period} の {column} の値「{value['$']}」が数値でない。"
            ) from None
        if period in cells.setdefault(column, {}):
            raise EstatHojinFormatError(f"{where} の {period} の {column} が重なっている。")
        cells[column][period] = number

    columns = pd.MultiIndex.from_product([list(ITEMS), list(INDUSTRIES)], names=["item", "industry"])
    missing = [c for c in columns if c not in cells]
    if missing:
        raise EstatHojinFormatError(f"{where} に値のない (調査項目, 業種) がある：{missing}")
    df = pd.DataFrame({c: pd.Series(cells[c]) for c in columns})
    df.columns = columns
    df.index = pd.PeriodIndex(df.index, freq="Q")
    df = df.reindex(pd.period_range(df.index.min(), df.index.max(), freq="Q"))
    for column in columns:
        series = df[column]
        within = series.loc[series.first_valid_index() :]
        if within.isna().any():
            raise EstatHojinFormatError(
                f"{where} の {column} の期間が途切れている({within[within.isna()].index[0]} がない)。"
            )
    return df.astype(float)


def check_names(found: list[dict], declared: dict[str, str], what: str, where: str) -> None:
    names = {c["@code"]: c["@name"] for c in found}
    if names != declared:
        raise EstatHojinFormatError(
            f"{where} の{what}が宣言と食い違う(宣言：{declared}、応答：{names})。"
        )


def as_list(value: dict | list) -> list:
    """e-Stat の応答は、要素が1つのときはリストでなく1つの値になる。"""
    return value if isinstance(value, list) else [value]
