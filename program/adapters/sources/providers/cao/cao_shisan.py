"""内閣府「中長期の経済財政に関する試算」の計数表(Research-Spec.md 8章の15.)。

シナリオAの伸び率(仕様書5章)に用いる、現状投影ケースの年度ごとの消費者物価上昇率と賃金上昇率を読む。
版は2026年7月30日の試算に固定する。計数表は試算のたびに同じ URL のまま差し替わり、ファイルの中にも
版を表す日付がないため、ファイルの作成情報の更新日時(2026-08-06 00:48:55 UTC)で確かめる。

load は現状投影ケースの2つの指標を、表にある全年度(2002〜2040年度)、元の単位(%)のまま返す。
6：4の加重平均の計算と、用いる年度(2027〜2031年度)の切り出しは scenarios の側で行う。
"""

import datetime
import io

import openpyxl
import pandas as pd

from ...base import FileSource, Remote

VERSION = "2026年7月30日"
URL = "https://www5.cao.go.jp/keizai2/keizai-syakai/shisan/keisuuhyo.xlsx"
FILE = "keisuuhyo.xlsx"
MODIFIED = datetime.datetime(2026, 8, 6, 0, 48, 55)
"""2026年7月30日の試算の計数表の、作成情報の更新日時(UTC)。"""

SHEET = "計数表 (長期)"
CASE = "現状投影ケース"
YEAR_LABEL = "年度"
"""年度の行のA列の見出し(空白を除いたもの)。"""
SERIES = ("消費者物価上昇率", "賃金上昇率")
LAST = pd.Period("2040", "Y")


class CaoShisanFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class CaoShisanSource(FileSource):
    """中長期の経済財政に関する試算の計数表。"""

    name = "cao_shisan"
    items = {"keisuuhyo": Remote(file=FILE, url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したファイルを読む。

        Returns:
            行は年度の PeriodIndex(freq="Y")で、最後の年度は2040年度。列は 消費者物価上昇率・賃金上昇率、
            値は % の float。

        Raises:
            CaoShisanFormatError: 更新日時が版と食い違う、シートがない、現状投影ケースの見出しがない・
                2つ以上ある、年度の行が読めない・途切れている・最後の年度が2040年度でない、指標の行がない・
                2つ以上ある、値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), f"{path}")


def parse(content: bytes, where: str) -> pd.DataFrame:
    """計数表の Excel から、現状投影ケースの消費者物価上昇率と賃金上昇率の表を作る。"""
    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    modified = book.properties.modified
    if modified != MODIFIED:
        raise CaoShisanFormatError(
            f"{where} の更新日時が {modified} で、{VERSION}の試算の計数表({MODIFIED})でない。"
        )
    if SHEET not in book.sheetnames:
        raise CaoShisanFormatError(f"{where} にシート「{SHEET}」がない。")
    rows = [list(r) for r in book[SHEET].iter_rows(values_only=True)]

    starts = [i for i, r in enumerate(rows) if CASE in (text(r, 0), text(r, 1))]
    if len(starts) != 1:
        raise CaoShisanFormatError(f"{where} に「{CASE}」の見出しが1つだけある形でない({len(starts)} 個)。")
    block = rows[starts[0] + 1 :]
    # 次のケースの見出し(B列に文字がある行)の手前までを、このケースの表とする
    end = next((i for i, r in enumerate(block) if text(r, 1)), len(block))
    block = block[:end]

    header = next((r for r in block if text(r, 0) == YEAR_LABEL), None)
    if header is None:
        raise CaoShisanFormatError(f"{where} の「{CASE}」に年度の行がない。")
    columns: list[tuple[int, pd.Period]] = []
    for index in range(1, len(header)):
        value = header[index]
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise CaoShisanFormatError(f"{where} の年度の見出し「{value}」が読めない。")
        period = pd.Period(str(value), "Y")
        if columns and period != columns[-1][1] + 1:
            raise CaoShisanFormatError(f"{where} の年度が途切れている({columns[-1][1]} の次が {period})。")
        columns.append((index, period))
    if not columns or columns[-1][1] != LAST:
        last = columns[-1][1] if columns else None
        raise CaoShisanFormatError(f"{where} の最後の年度が {last} で、{LAST} でない。")

    data: dict[str, list[float]] = {}
    for series in SERIES:
        found = [r for r in block if text(r, 0) == series]
        if len(found) != 1:
            raise CaoShisanFormatError(
                f"{where} の「{CASE}」に「{series}」の行が1つだけある形でない({len(found)} 行)。"
            )
        (row,) = found
        values: list[float] = []
        for index, period in columns:
            value = row[index] if index < len(row) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise CaoShisanFormatError(f"{where} の {period} の{series}の値「{value}」が数値でない。")
            values.append(float(value))
        data[series] = values
    return pd.DataFrame(data, index=pd.PeriodIndex([p for _, p in columns], freq="Y"))


def text(row: list, index: int) -> str:
    """欄の文字列。空白(全角を含む)は除く。"""
    value = row[index] if index < len(row) else None
    return "" if value is None else "".join(str(value).split())
