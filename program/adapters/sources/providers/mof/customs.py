"""財務省「貿易統計」の輸出入額の推移(Research-Spec.md 8章の13.)。

年別の地域(国)別の輸出入額(輸出の割合による重み、仕様書6.3節)と、月別の品目別の輸入額
(JCC の元になる原油及び粗油の金額と数量、仕様書6.3節)を取得する。CSV(cp932)をそのまま保存する。

年別は2025年までの版に固定する。月別は最近の月の値が速報で後から直されるため、版を決めない。

年別の load は、そのファイルの輸出の列をすべて返す。使う国・地域(EU27・英国・ASEANの6か国など)を
選ぶのは preprocess の側で行う。貿易統計の EU・ASEAN の合計(d42ca010・d42ca012)は、その年の加盟国の
合計であり用いないため取得しない。
"""

import csv
import io
import re

import pandas as pd

from ...base import FileSource, Remote

BASE_URL = "https://www.customs.go.jp/toukei/suii/html/data"
ANNUAL_VERSION = "2025年まで"
ANNUAL_FIRST = pd.Period("1979", "Y")
ANNUAL_LAST = pd.Period("2025", "Y")
MONTHLY_FIRST = pd.Period("1988-01", "M")

ANNUAL_KEYS = ("d41ca", *(f"d42ca{i:03d}" for i in range(1, 10)))
"""年別の世界の合計(d41ca)と、地域ごとの国別の輸出入額(d42ca001〜009。アジア〜特殊地域で、全ての国を含む)。"""

MONTHLY_KEY = "d61ma"
"""月別の世界の品目別の輸入額。"""

CRUDE_OIL = "30301"
"""概況品コード：原油及び粗油。"""

TOTAL = "Total"
"""列の国コードのうち、ファイルの合計を表すもの。"""

ANNUAL_TITLE = ("【年別】", "（単位：千円）")
MONTHLY_TITLE = ("【月別】", "（輸入）")
ANNUAL_COLUMN = re.compile(r"^(Exp|Imp)-(Total|\d+)$")
YEAR = re.compile(r"^\d{4}$")
MONTH = re.compile(r"^(\d{4})/(\d{2})$")
MISSING = "-"


class CustomsFormatError(ValueError):
    """保存した CSV が、想定した形になっていない。"""


class CustomsSource(FileSource):
    """貿易統計の輸出入額の推移。"""

    name = "customs"
    items = {
        **{
            key: Remote(file=f"{key}.csv", url=f"{BASE_URL}/{key}.csv", version=ANNUAL_VERSION)
            for key in ANNUAL_KEYS
        },
        MONTHLY_KEY: Remote(file=f"{MONTHLY_KEY}.csv", url=f"{BASE_URL}/{MONTHLY_KEY}.csv"),
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存した CSV を読む。

        Returns:
            年別(d41ca・d42ca001〜009)：行は年の PeriodIndex(freq="Y")、列は輸出の
            (国コード, 国名) の MultiIndex(合計は ("Total", ""))、値は千円の float。
            月別(d61ma)：行は月の PeriodIndex(freq="M")で、公表されている最後の月まで。
            列は原油及び粗油の ("30301", "数量")・("30301", "金額")、値は kL と千円の float。

        Raises:
            CustomsFormatError: 見出しの形が想定と食い違う、国コードが重なっている、
                期間が途切れている・最初と最後が想定と食い違う、値が数値でない場合。
        """
        path = self.path(key)
        text = path.read_bytes().decode("cp932")
        if key == MONTHLY_KEY:
            return parse_monthly(text, f"{path}")
        return parse_annual(text, f"{path}")


def parse_annual(text: str, where: str) -> pd.DataFrame:
    """年別の CSV を、輸出の (国コード, 国名) を列とする表にする。"""
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) <= 4 or not all(word in rows[0][0] for word in ANNUAL_TITLE) or rows[2][0] != "Years":
        raise CustomsFormatError(f"{where} の見出しが年別の輸出入額の形でない。")
    codes, names = rows[2], rows[3]

    columns: list[tuple[int, tuple[str, str]]] = []
    seen: set[str] = set()
    for index, field in enumerate(codes[1:], start=1):
        match = ANNUAL_COLUMN.match(field.strip())
        if match is None:
            raise CustomsFormatError(f"{where} の {index + 1} 列目の符号「{field}」が読めない。")
        if field.strip() in seen:
            raise CustomsFormatError(f"{where} の列の符号 {field.strip()} が重なっている。")
        seen.add(field.strip())
        if match[1] == "Exp":
            name = "" if match[2] == TOTAL else cell(names, index).strip()
            columns.append((index, (match[2], name)))

    periods: list[pd.Period] = []
    values: list[list[float]] = []
    for row in rows[4:]:
        label = row[0].strip()
        if YEAR.match(label) is None:
            raise CustomsFormatError(f"{where} の年の欄「{row[0]}」が読めない。")
        period = pd.Period(label, "Y")
        expected = periods[-1] + 1 if periods else ANNUAL_FIRST
        if period != expected:
            raise CustomsFormatError(f"{where} の年が {expected} の行で {period} になっている。")
        periods.append(period)
        values.append([number(cell(row, i), f"{where} の {period} の {label_of(c)}") for i, c in columns])

    if periods[-1] != ANNUAL_LAST:
        raise CustomsFormatError(
            f"{where} の最後の年が {periods[-1]} で、版({ANNUAL_VERSION})と食い違う。"
        )
    return pd.DataFrame(
        values,
        index=pd.PeriodIndex(periods, freq="Y"),
        columns=pd.MultiIndex.from_tuples([c for _, c in columns], names=["code", "name"]),
    )


def parse_monthly(text: str, where: str) -> pd.DataFrame:
    """月別の CSV から、原油及び粗油の数量と金額の表を作る。"""
    rows = list(csv.reader(io.StringIO(text)))
    if (
        len(rows) <= 7
        or not all(word in rows[0][0] for word in MONTHLY_TITLE)
        or rows[4][0] != "概況品コード"
        or rows[6][0] != "Years/Months"
    ):
        raise CustomsFormatError(f"{where} の見出しが月別の品目別の輸入額の形でない。")
    code = f"'{CRUDE_OIL}'"
    if rows[4].count(code) != 1:
        raise CustomsFormatError(f"{where} に概況品コード {CRUDE_OIL} の列が1つだけある形でない。")
    index = rows[4].index(code)
    header = [(cell(rows[5], i), cell(rows[6], i)) for i in (index, index + 1)]
    if header != [("数量", "(単位：KL)"), ("金額", "(千円)")]:
        raise CustomsFormatError(f"{where} の {CRUDE_OIL} の列が数量(kL)と金額(千円)でない：{header}")

    periods: list[pd.Period] = []
    values: list[list[float]] = []
    unpublished: pd.Period | None = None
    for row in rows[7:]:
        match = MONTH.match(row[0].strip())
        if match is None:
            raise CustomsFormatError(f"{where} の月の欄「{row[0]}」が読めない。")
        period = pd.Period(year=int(match[1]), month=int(match[2]), freq="M")
        last = unpublished or (periods[-1] if periods else None)
        expected = last + 1 if last is not None else MONTHLY_FIRST
        if period != expected:
            raise CustomsFormatError(f"{where} の月が {expected} の行で {period} になっている。")
        fields = [cell(row, i).strip() for i in (index, index + 1)]
        if fields == [MISSING, MISSING]:
            unpublished = period  # まだ公表されていない月。これより後もすべて「-」でなければならない
            continue
        if unpublished is not None:
            raise CustomsFormatError(f"{where} の {unpublished} が「-」なのに、後の {period} に値がある。")
        periods.append(period)
        values.append([number(f, f"{where} の {period} の {CRUDE_OIL}") for f in fields])

    if not periods:
        raise CustomsFormatError(f"{where} に公表されている月がない。")
    return pd.DataFrame(
        values,
        index=pd.PeriodIndex(periods, freq="M"),
        columns=pd.MultiIndex.from_tuples(
            [(CRUDE_OIL, "数量"), (CRUDE_OIL, "金額")], names=["code", "measure"]
        ),
    )


def label_of(column: tuple[str, str]) -> str:
    code, name = column
    return f"{code}({name})" if name else code


def cell(row: list[str], index: int) -> str:
    return row[index] if index < len(row) else ""


def number(text: str, what: str) -> float:
    try:
        return float(text.strip())
    except ValueError:
        raise CustomsFormatError(f"{what} の値「{text}」が数値でない。") from None
