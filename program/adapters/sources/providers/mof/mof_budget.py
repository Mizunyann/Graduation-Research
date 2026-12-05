"""財務省「予算書・決算書データベース」の一般会計の予定経費要求書(Research-Spec.md 8章の2.)。

科学技術振興費の2025年度と2026年度の予算(仕様書6.4節の前処理の5.)を読むため、一般会計の
歳入予算明細書及び歳出予定経費要求書(科目別内訳)の CSV(zip)をそのまま保存する。取得するものは、
2025年度・2026年度の当初予算と補正予算(第1号)の4つ。版はそれぞれの予算に固定する。

load は、歳出の CSV(zip の中の b.csv)のうち、主要経費別分類コードが13(科学技術振興費)の目の行を返す。
合計するのは preprocess の側で行う。エネルギー対策特別会計の予算は、財政統計の第9表から読む。
"""

import csv
import io
import zipfile
from dataclasses import dataclass

import pandas as pd

from ...base import FileSource, Remote

BASE_URL = "https://www.bb.mof.go.jp/server"
CODE_FIELD = "主要経費別分類コード"
SCIENCE = "13"
"""主要経費別分類コードの科学技術振興費。"""

TEXT_FIELDS = ["所管", "組織", "項コード", CODE_FIELD, "項名", "目名"]
"""load で返す、金額でない列。"""


@dataclass(frozen=True)
class Budget:
    """予算ごとの宣言。

    Attributes:
        path: URL の server/ より後ろ。
        version: 版。
        amounts: 返す金額の列(千円)。見出しに年度が入るため、版の確かめにもなる。
    """

    path: str
    version: str
    amounts: tuple[str, ...]


BUDGETS: dict[str, Budget] = {
    "fy2025_initial": Budget(
        "2025/csv/DL202511001.zip",
        "令和7年度一般会計予算(修正成立)",
        ("令和7年度要求額(千円)", "前年度予算額(千円)"),
    ),
    "fy2025_supplementary": Budget(
        "2025/csv/DL202521001.zip",
        "令和7年度一般会計補正予算(第1号)",
        ("令和7年度成立予算額(千円)", "補正要求差引額(千円)", "改令和7年度予算額(千円)"),
    ),
    "fy2026_initial": Budget(
        "2026/csv/DL202611001.zip",
        "令和8年度一般会計予算",
        ("令和8年度要求額(千円)", "前年度予算額(千円)"),
    ),
    "fy2026_supplementary": Budget(
        "2026/csv/DL202621001.zip",
        "令和8年度一般会計補正予算(第1号)",
        ("令和8年度成立予算額(千円)", "補正要求差引額(千円)", "改令和8年度予算額(千円)"),
    ),
}
"""key → 予算の宣言。"""


class MofBudgetFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class MofBudgetSource(FileSource):
    """予算書・決算書データベースの一般会計の予定経費要求書。"""

    name = "mof_budget"
    items = {
        key: Remote(file=budget.path.rsplit("/", 1)[1], url=f"{BASE_URL}/{budget.path}", version=budget.version)
        for key, budget in BUDGETS.items()
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した zip の歳出の CSV を読む。

        Returns:
            主要経費別分類コードが13の目の行。列は TEXT_FIELDS と BUDGETS[key].amounts、金額は千円の float。
            補正予算では、補正のあった目の行だけが載る(2026年度の補正予算第1号には13の目がなく、0行になる)。

        Raises:
            MofBudgetFormatError: zip に歳出の CSV が1つだけある形でない、列の見出しが想定と食い違う、
                金額が数値でない場合。
        """
        path = self.path(key)
        return parse(path.read_bytes(), BUDGETS[key], f"{path}")


def parse(content: bytes, budget: Budget, where: str) -> pd.DataFrame:
    """zip の歳出の CSV から、科学技術振興費の目の行を取り出す。"""
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise MofBudgetFormatError(f"{where} は zip でない。") from None
    names = [n for n in archive.namelist() if n.endswith("b.csv")]
    if len(names) != 1:
        raise MofBudgetFormatError(f"{where} に歳出の CSV(〜b.csv)が1つだけある形でない：{archive.namelist()}")
    what = f"{where} の {names[0]}"
    rows = list(csv.reader(io.StringIO(archive.read(names[0]).decode("utf-8-sig"))))
    if not rows:
        raise MofBudgetFormatError(f"{what} が空である。")
    header = rows[0]
    missing = [f for f in (*TEXT_FIELDS, *budget.amounts) if f not in header]
    if missing:
        raise MofBudgetFormatError(f"{what} に列 {', '.join(missing)} がない({budget.version}の形でない)。")

    position = {f: header.index(f) for f in (*TEXT_FIELDS, *budget.amounts)}
    records: list[dict] = []
    for row in rows[1:]:
        if len(row) != len(header):
            raise MofBudgetFormatError(f"{what} の行の欄の数が見出しと違う：{row}")
        if row[position[CODE_FIELD]] != SCIENCE:
            continue
        record: dict = {f: row[position[f]] for f in TEXT_FIELDS}
        for field in budget.amounts:
            text = row[position[field]]
            try:
                record[field] = float(text)
            except ValueError:
                raise MofBudgetFormatError(
                    f"{what} の {record['項名']}・{record['目名']} の「{field}」の値「{text}」が数値でない。"
                ) from None
        records.append(record)
    return pd.DataFrame(records, columns=[*TEXT_FIELDS, *budget.amounts])
