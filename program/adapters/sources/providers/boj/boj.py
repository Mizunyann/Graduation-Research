"""日本銀行「時系列統計データ検索サイト」の API(Research-Spec.md 8章の4.)。

取得するものは DB ごとに1つとし、key は DB 名とする。API の応答(cp932 の CSV)をそのまま保存する。
応答には取得した日時(DATE の行)が入るため、取り直すたびに中身のハッシュ値が変わる。

load は全期間・月次・元の単位のまま返す。推定に用いる期間で切るのは preprocess の側で行う。
"""

import io

import pandas as pd

from ...base import FileSource, Remote

API_URL = "https://www.stat-search.boj.or.jp/api/v1/getDataCode"

SERIES: dict[str, tuple[str, ...]] = {
    # 政府債務(億円、月末)。合計、内国債、国庫短期証券、借入金、一時借入金、
    # 所有者別での日本銀行の残高(= 内国債 ＋ 国庫短期証券)
    "PF02": (
        "PFGD1",
        "PFGD11",
        "PFGD@01",
        "PFGD18",
        "PFGD19",
        "PFGD220",
        "PFGD221",
        "PFGD@04",
    ),
    # 無担保コールレート・オーバーナイト物の月平均(年%)
    "FM02": ("STRACLUCON",),
    # 名目実効為替レート指数(2020年＝100)
    "FM09": ("FX180110001",),
    # 日本銀行勘定の当座預金と発行銀行券(億円、月末)
    "BS01": ("MABJML11", "MABJML1"),
    # 東京市場のドル・円(1ドルにつき円)。17時時点の月中平均、中心相場の月末
    "FM08": ("FXERM07", "FXERM08"),
}
"""DB 名 → 取得する系列コード。load の列はこの順に並べる。"""

HEADER_FIELD = "SERIES_CODE"
"""表の見出しの行の最初の欄。これより上は問い合わせの結果の情報。"""


class BojFormatError(ValueError):
    """保存した応答が、想定した形になっていない。"""


class BojSource(FileSource):
    """日本銀行の時系列統計。"""

    name = "boj"
    items = {
        db: Remote(
            file=f"{db}.csv",
            url=API_URL,
            params={"format": "csv", "lang": "jp", "db": db, "code": ",".join(codes)},
        )
        for db, codes in SERIES.items()
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した応答を読む。

        Returns:
            行は月次の PeriodIndex(freq="M")、列は SERIES[key] の系列コード、値は元の単位の float。

        Raises:
            BojFormatError: 応答が正常の終了でない、続きがある(途中までしか取れていない)、
                系列が宣言と食い違う、取得したデータが月次でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes().decode("cp932"), key, f"{path}")


def parse(text: str, key: str, where: str) -> pd.DataFrame:
    """API の応答の CSV を、SERIES[key] の系列コードを列とする表にする。"""
    codes = SERIES[key]
    lines = text.splitlines()
    info: dict[str, list[str]] = {}
    for i, line in enumerate(lines):
        fields = line.split(",")
        if fields[0] == HEADER_FIELD:
            body = "\n".join(lines[i:])
            break
        info[fields[0]] = fields[1:]
    else:
        raise BojFormatError(f"{where} に表の見出し({HEADER_FIELD})の行がない。")

    if info.get("STATUS") != ["200"]:
        message = ",".join(info.get("MESSAGE", []))
        raise BojFormatError(f"{where} は正常に終了した応答でない：{info.get('STATUS')} {message}")
    if any(info.get("NEXTPOSITION", [])):
        raise BojFormatError(f"{where} には続きがあり、途中までしか取れていない。")

    table = pd.read_csv(io.StringIO(body), dtype={"SURVEY_DATES": str, "VALUES": float})
    found = set(table["SERIES_CODE"])
    missing = [c for c in codes if c not in found]
    extra = sorted(found - set(codes))
    if missing or extra:
        raise BojFormatError(
            f"{where} の系列が宣言と食い違う(ない：{', '.join(missing) or 'なし'}、"
            f"余分：{', '.join(extra) or 'なし'})。--refetch boj:{key} で取り直すこと。"
        )
    not_monthly = sorted(set(table.loc[table["FREQUENCY"] != "MONTHLY", "SERIES_CODE"]))
    if not_monthly:
        raise BojFormatError(f"{where} の {', '.join(not_monthly)} が月次でない。")

    table["period"] = pd.to_datetime(table["SURVEY_DATES"], format="%Y%m").dt.to_period("M")
    wide = table.pivot(index="period", columns="SERIES_CODE", values="VALUES")
    wide = wide.reindex(columns=list(codes))
    wide.index.name = None
    wide.columns.name = None
    return wide
