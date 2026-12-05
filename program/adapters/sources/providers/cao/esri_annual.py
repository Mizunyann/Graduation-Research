"""内閣府 経済社会総合研究所「国民経済計算」の年次推計の付表22「固定資本マトリックス(名目)」(Research-Spec.md 8章の12.)。

公的固定資本形成から差し引く公的部門の研究開発の分(仕様書6.4節)を作るため、1シートが1暦年の Excel を
そのまま保存する。版は2024年度年次推計(1994〜2024年)に固定する。

load は、研究・開発と総固定資本形成合計のうち公的部門(公的非金融企業、公的金融機関、一般政府)の値を、
暦年・元の単位(10億円)のまま返す。部門を足すのと、2025年以降を延ばすのは preprocess の側で行う。
"""

import io
import re

import openpyxl
import pandas as pd

from ...base import FileSource, Remote

VERSION = "2024年度年次推計"
URL = "https://www.esri.cao.go.jp/jp/sna/data/data_list/kakuhou/files/2024/tables/2024s22n_jp.xlsx"
TITLE = "22．固定資本マトリックス（名目）"
UNIT = "（単位：１０億円）"
FIRST = pd.Period("1994", "Y")
LAST = pd.Period("2024", "Y")

ASSETS = {"研究・開発": "（１）研究・開発", "総固定資本形成合計": "総固定資本形成合計"}
"""load の資産の名前 → A列の見出し(空白を除いたもの)。"""

SECTORS = {
    # load の部門の名前 → (列の位置, 6行目の見出し, 7〜8行目の見出し)。見出しは空白を除いたもの
    "公的非金融企業": (4, "非金融法人企業", "公的"),
    "公的金融機関": (7, "金融機関", "公的"),
    "一般政府": (8, "一般政府", ""),
}
SECTOR_ROW = 6
"""制度部門の見出しの行(0 から数える)。公的・民間の見出しはその下の行にある。"""
PUBLIC_ROW = 7
YEAR = re.compile(r"暦年（(\d{4})）")


class EsriAnnualFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class EsriAnnualSource(FileSource):
    """国民経済計算の年次推計の固定資本マトリックス。"""

    name = "esri_annual"
    items = {"fixed_capital_matrix": Remote(file="2024s22n_jp.xlsx", url=URL, version=VERSION)}

    def load(self, key: str) -> pd.DataFrame:
        """保存したファイルを読む。

        Returns:
            行は年の PeriodIndex(freq="Y")で1994〜2024年。列は (資産, 部門) の MultiIndex、値は10億円の float。

        Raises:
            EsriAnnualFormatError: 表の名前・単位が想定と食い違う、シートの年が読めない・途切れている・
                最後の年が2024年でない、列の見出しが想定と食い違う、行がない・2つ以上ある、
                値が空か数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), f"{path}")


def parse(content: bytes, where: str) -> pd.DataFrame:
    """Excel のファイルから、公的部門の研究開発と総固定資本形成の表を作る。"""
    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    years: list[pd.Period] = []
    values: list[list[float]] = []
    for sheet in book.sheetnames:
        rows = [list(r) for r in book[sheet].iter_rows(values_only=True)]
        what = f"{where} のシート「{sheet}」"
        year = read_year(rows, what)
        expected = years[-1] + 1 if years else FIRST
        if year != expected:
            raise EsriAnnualFormatError(f"{what} の年が {year} で、{expected} でない。")
        check_header(rows, what)
        years.append(year)
        values.append(read_values(rows, what, year))

    if not years or years[-1] != LAST:
        last = years[-1] if years else "なし"
        raise EsriAnnualFormatError(f"{where} の最後の年が {last} で、版({VERSION}：{LAST})と食い違う。")
    columns = pd.MultiIndex.from_tuples(
        [(asset, sector) for asset in ASSETS for sector in SECTORS], names=["asset", "sector"]
    )
    return pd.DataFrame(values, index=pd.PeriodIndex(years, freq="Y"), columns=columns)


def read_year(rows: list[list], what: str) -> pd.Period:
    if len(rows) <= PUBLIC_ROW or clean(cell(rows[0], 0)) != TITLE:
        raise EsriAnnualFormatError(f"{what} の表の名前が「{TITLE}」でない。")
    heading = clean(cell(rows[4], 0)) if len(rows) > 4 else ""
    match = YEAR.search(heading)
    if not heading.startswith(UNIT) or match is None:
        raise EsriAnnualFormatError(f"{what} の単位と年の欄「{heading}」が読めない。")
    return pd.Period(match[1], "Y")


def check_header(rows: list[list], what: str) -> None:
    for name, (index, sector, public) in SECTORS.items():
        public_found = clean(cell(rows[PUBLIC_ROW], index))
        # 部門の見出しは、その部門の最初の列にしか書かれていないため、同じ行を左へたどって探す
        sector_found = next(
            (clean(cell(rows[SECTOR_ROW], i)) for i in range(index, 0, -1) if clean(cell(rows[SECTOR_ROW], i))),
            "",
        )
        if sector_found != sector or public_found != public:
            raise EsriAnnualFormatError(
                f"{what} の {index + 1} 列目が{name}の列でない(部門：{sector_found}、公的・民間：{public_found})。"
            )


def read_values(rows: list[list], what: str, year: pd.Period) -> list[float]:
    labels = [clean(cell(r, 0)) for r in rows]
    result: list[float] = []
    for asset, label in ASSETS.items():
        if labels.count(label) != 1:
            raise EsriAnnualFormatError(f"{what} に「{label}」の行が1つだけある形でない。")
        row = rows[labels.index(label)]
        for sector, (index, _, _) in SECTORS.items():
            value = cell(row, index)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EsriAnnualFormatError(f"{what} の {year} の{asset}({sector})の値「{value}」が数値でない。")
            result.append(float(value))
    return result


def cell(row: list, index: int):
    return row[index] if index < len(row) else None


def clean(value) -> str:
    """見出しの空白(全角を含む)と改行を除く。"""
    return "" if value is None else re.sub(r"\s+", "", str(value))
