"""財務省「外国為替資金特別会計の外貨建資産の内訳及び運用収入の内訳等」の Excel(Research-Spec.md 8章の18.)。

外貨準備の利回り r^FX(仕様書6.5.3節)に用いる、外貨定期預け金と外貨証券の運用資産利回りを読む。ファイルは
年度ごとに公表日の入った名前で出るため、版は令和7年度(2026年11月9日公表)に固定し、表の名前で確かめる。

load は「3. 外貨定期預け金及び外貨証券に係る運用資産利回り」の表(運用収入・運用資産平残・運用資産利回りの
3行)を、元の単位のまま返す。金額は百万円、利回りは比率(0.0243 なら 2.43%)。1.と2.の表は使わないため読まない。
"""

import io
import unicodedata

import openpyxl
import pandas as pd

from ...base import FileSource, Remote

VERSION = "令和7年度"
URL = "https://www.mof.go.jp/policy/international_policy/reference/gaitametokkai/gaitametokkai_20261109.xlsx"
TITLE = f"{VERSION} 外国為替資金特別会計の外貨建資産の内訳及び運用収入の内訳等"
SECTION = "3. 外貨定期預け金及び外貨証券に係る運用資産利回り"
UNIT = "(単位:百万円)"
HEADER = [VERSION, "対前年度比増減額"]
ROWS = ("運用収入", "運用資産平残", "運用資産利回り")
LABEL_COLUMN = 1
VALUE_COLUMNS = (7, 13)
"""令和7年度と対前年度比増減額の列(0 から数える)。"""


class MofFxFundFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class MofFxFundSource(FileSource):
    """外国為替資金特別会計の運用資産利回り(令和7年度)。"""

    name = "mof_fx_fund"
    items = {"gaitametokkai": Remote(file="gaitametokkai_20261109.xlsx", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したファイルを読む。

        Returns:
            行は 運用収入・運用資産平残・運用資産利回り。列は 令和7年度・対前年度比増減額、値は金額が百万円、
            利回りが比率の float。

        Raises:
            MofFxFundFormatError: シートが1枚でない、表の名前が版と食い違う、3.の表がない、単位・列の見出しが
                想定と食い違う、行がないか2つ以上ある、値が数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), f"{path}")


def parse(content: bytes, where: str) -> pd.DataFrame:
    """Excel のファイルから、運用資産利回りの表を作る。"""
    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    if len(book.sheetnames) != 1:
        raise MofFxFundFormatError(f"{where} のシートが {len(book.sheetnames)} 枚で、1枚でない。")
    return build([list(r) for r in book.worksheets[0].iter_rows(values_only=True)], where)


def build(rows: list[list], where: str) -> pd.DataFrame:
    """シートの行(openpyxl の値のまま)から、運用資産利回りの表を作る。"""
    texts = [[text(r, i) for i in range(len(r))] for r in rows]
    if not any(normalize(TITLE) in cells for cells in texts):
        raise MofFxFundFormatError(f"{where} に表の名前「{TITLE}」がなく、{VERSION}の版でない。")
    starts = [i for i, cells in enumerate(texts) if normalize(SECTION) in cells]
    if len(starts) != 1:
        raise MofFxFundFormatError(f"{where} に「{SECTION}」の表が1つだけある形でない({len(starts)} 個)。")
    body = texts[starts[0] + 1 :]
    raw = rows[starts[0] + 1 :]
    if not any(normalize(UNIT) in cells for cells in body[:2]):
        raise MofFxFundFormatError(f"{where} の3.の表の単位が「{UNIT}」でない。")
    header = next((cells for cells in body[:3] if normalize(HEADER[0]) in cells), None)
    if header is None or [cell(header, i) for i in VALUE_COLUMNS] != [normalize(h) for h in HEADER]:
        raise MofFxFundFormatError(f"{where} の3.の表の列の見出しが {HEADER} でない。")

    data: list[list[float]] = []
    for name in ROWS:
        found = [r for cells, r in zip(body, raw) if cell(cells, LABEL_COLUMN) == name]
        if len(found) != 1:
            raise MofFxFundFormatError(f"{where} の3.の表に「{name}」の行が1つだけある形でない({len(found)} 行)。")
        values: list[float] = []
        for index, column in zip(VALUE_COLUMNS, HEADER):
            value = found[0][index] if index < len(found[0]) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MofFxFundFormatError(f"{where} の{name}({column})「{value}」が数値でない。")
            values.append(float(value))
        data.append(values)
    return pd.DataFrame(data, index=pd.Index(ROWS, name="項目"), columns=HEADER)


def cell(cells: list[str], index: int) -> str:
    return cells[index] if index < len(cells) else ""


def text(row: list, index: int) -> str:
    value = row[index] if index < len(row) else None
    return "" if value is None else normalize(str(value))


def normalize(value: str) -> str:
    """全角の数字・括弧・コロンなどを半角にそろえ、空白を除く。"""
    return "".join(unicodedata.normalize("NFKC", value).split())
