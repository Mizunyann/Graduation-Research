"""財務省「財政統計」の第20表・第8表・第9表(Research-Spec.md 8章の2.)。

産業向け政府支出(仕様書6.4節)の元になる、科学技術振興費とエネルギー対策特別会計の決算を読む。
Excel のファイルをそのまま保存する。ファイルは毎年同じ URL のまま新しい年度が足され、第9表の予算の列も
1年ずつ進むため、版は2024年度決算までの版に固定し、読むたびに決算の最後の年度で確かめる。

- t20(第20表)：主要経費別の一般会計の決算額のうち、科学技術振興費(千円)
- t08(第8表)：特別会計別・勘定別の歳出決算額のうち、エネルギー関係の3つの特別会計(千円)
- t09(第9表)：特別会計の項別の歳出のうち、同じ3つの特別会計(千円)。2003〜2024年度の決算に加えて、
  2025年度の補正後の予算と2026年度の当初予算の列がある

どの勘定・項を足すか(原子力損害賠償支援勘定を除く、繰入を除くなど)は preprocess の側で決める。
値のない欄(「-」「ー」「－」)は NaN とする。
"""

import io
import re
import unicodedata
from collections.abc import Iterator

import numpy as np
import openpyxl
import pandas as pd

from ...base import FileSource, Remote

BASE_URL = "https://www.mof.go.jp/policy/budget/reference/statistics"
VERSION = "2024年度決算まで"
LAST_SETTLEMENT = pd.Period("2024", "Y")
"""決算の最後の年度。"""

SETTLEMENT = "決算"
SUPPLEMENTARY = "補正後予算"
INITIAL = "当初予算"
KINDS = {"": SETTLEMENT, "(補正予算)": SUPPLEMENTARY, "(当初予算)": INITIAL}
"""第9表の年度の見出しの後ろの語 → 区分。"""

ENERGY_ACCOUNTS = ("エネルギー対策", "電源開発促進対策", "石油及びエネルギー需給構造高度化対策")
"""エネルギー関係の特別会計(2007年度に後の2つが統合されてエネルギー対策特別会計になった)。"""

ERAS = {"昭和": 1925, "平成": 1988, "令和": 2018}
YEAR_LABEL = re.compile(r"^(昭和|平成|令和)?(元|\d+)(年度)?(\(補正予算\)|\(当初予算\))?$")
MISSING = {"-", "ー", "－", "—"}
"""値のない欄の印(正規化の後)。"""

T20_TITLE = "主要経費別分類による一般会計歳出予算現額及び決算額"
T20_ITEM = "科学技術振興費"
T08_TITLE_SHEETS = ("昭和45－平成17年度", "平成18－28年度", "平成29－令和6年度")
"""第8表のうち、1970〜2024年度を含むシート。"""
T08_CONTINUATIONS = {"構造高度化対策", "構造高度化勘定"}
"""第8表で、前の行の名前の続きとして書かれる語(特別会計と勘定の名前が2行に分かれる)。"""
T09_SHEET = "第９表"


class MofFiscalStatsFormatError(ValueError):
    """保存したファイルが、想定した形になっていない。"""


class MofFiscalStatsSource(FileSource):
    """財務省の財政統計。"""

    name = "mof_fiscal_stats"
    items = {
        key: Remote(file=f"{number}.xlsx", url=f"{BASE_URL}/{number}.xlsx", version=VERSION)
        for key, number in (("t20", "20"), ("t08", "08"), ("t09", "09"))
    }

    def load(self, key: str) -> pd.DataFrame:
        """保存したファイルを読む。

        Returns:
            t20：行は年度の PeriodIndex(freq="Y")、列は 科学技術振興費。
            t08：行は年度の PeriodIndex(freq="Y")、列は (特別会計, 勘定) の MultiIndex(勘定のない行は "")。
            t09：行は (年度, 区分) の MultiIndex(区分は 決算・補正後予算・当初予算)、
                列は (特別会計, 勘定, 項) の MultiIndex。
            値は千円の float(値のない欄は NaN)。

        Raises:
            MofFiscalStatsFormatError: 表の名前・単位・見出しが想定と食い違う、年度が読めない・途切れている、
                決算の最後の年度が2024年度でない、必要な行がない・重なっている、値が数値でも値のない印でもない場合。
        """
        path = self.path(key)
        book = openpyxl.load_workbook(io.BytesIO(path.read_bytes()), read_only=True, data_only=True)
        parse = {"t20": parse_t20, "t08": parse_t08, "t09": parse_t09}[key]
        return parse(book, f"{path}")


def parse_t20(book, where: str) -> pd.DataFrame:
    """第20表から、年度ごとの科学技術振興費の決算額を読む。"""
    years: list[pd.Period] = []
    values: list[float] = []
    first = sheet_rows(book, book.sheetnames[0]) if book.sheetnames else []
    if not first or T20_TITLE not in norm(cell(first[0], 0)):
        raise MofFiscalStatsFormatError(f"{where} の最初のシートに表の名前「{T20_TITLE}」がない。")
    for sheet in book.sheetnames:
        rows = sheet_rows(book, sheet)
        if len(rows) <= 3 or norm(cell(rows[3], 1)) != "主要経費別":
            continue  # 注のシート
        what = f"{where} のシート「{sheet}」"
        if "(単位:千円)" not in [norm(c) for c in rows[1]]:
            raise MofFiscalStatsFormatError(f"{what} の単位が千円でない。")
        header = [norm(c) for c in rows[3]]
        if header[1:5] != ["主要経費別", "", "予算現額", "決算額"]:
            raise MofFiscalStatsFormatError(f"{what} の列の見出しが想定と食い違う：{header[1:5]}")
        year, _ = fiscal_year(norm(cell(rows[2], 0)), None, what)
        expected = years[-1] + 1 if years else year
        if year != expected:
            raise MofFiscalStatsFormatError(f"{what} の年度が {year} で、{expected} でない。")
        found = [r for r in rows if norm(cell(r, 1)) == T20_ITEM]
        if len(found) != 1:
            raise MofFiscalStatsFormatError(f"{what} に「{T20_ITEM}」の行が1つだけある形でない。")
        years.append(year)
        values.append(number(cell(found[0], 4), f"{what} の {year} の{T20_ITEM}"))
    check_last(years, where)
    return pd.DataFrame({T20_ITEM: values}, index=pd.PeriodIndex(years, freq="Y"))


def parse_t08(book, where: str) -> pd.DataFrame:
    """第8表から、エネルギー関係の特別会計の勘定ごとの歳出決算額を読む。"""
    missing = [s for s in T08_TITLE_SHEETS if s not in book.sheetnames]
    if missing:
        raise MofFiscalStatsFormatError(f"{where} にシート「{'」「'.join(missing)}」がない。")
    frames: list[pd.DataFrame] = []
    for sheet in T08_TITLE_SHEETS:
        rows = sheet_rows(book, sheet)
        what = f"{where} のシート「{sheet}」"
        if len(rows) <= 5 or "(単位:千円)" not in [norm(c) for c in rows[2]]:
            raise MofFiscalStatsFormatError(f"{what} の単位が千円でない。")
        years = year_columns(rows[3], rows[4], what)
        data: dict[tuple[str, str], list[float]] = {}
        for account, sub, row in t08_rows(rows[5:]):
            if account not in ENERGY_ACCOUNTS:
                continue
            # 勘定に分かれる前の年度だけ特別会計の行に値があり、ほかの年度は空の欄になる
            values = [
                number(cell(row, c + 1), f"{what} の {y} の {account}・{sub}", empty_is_missing=True)
                for c, y in years
            ]
            if all(np.isnan(v) for v in values):
                continue  # 勘定の見出しだけの行と、このシートの期間にまだない勘定
            key = (account, sub)
            if key in data:
                raise MofFiscalStatsFormatError(f"{what} の {account}・{sub or '(勘定なし)'} が重なっている。")
            data[key] = values
        frames.append(pd.DataFrame(data, index=pd.PeriodIndex([y for _, y in years], freq="Y")))

    frame = pd.concat(frames).sort_index()
    years = list(frame.index)
    for before, after in zip(years, years[1:]):
        if after != before + 1:
            raise MofFiscalStatsFormatError(f"{where} の年度が途切れている({before} の次が {after})。")
    check_last(years, where)
    frame.columns = pd.MultiIndex.from_tuples(list(frame.columns), names=["account", "sub_account"])
    return frame.astype(float)


def t08_rows(rows: list[list]) -> Iterator[tuple[str, str, list]]:
    """第8表の行を、(特別会計, 勘定, 行) にする。2行に分かれた名前はつなぐ。"""
    account, sub = "", ""
    previous: tuple[str, str, list] | None = None
    for row in rows:
        first, second = norm(cell(row, 0)), norm(cell(row, 1))
        if first in T08_CONTINUATIONS:
            account += first
            if previous is not None:
                previous = (account, previous[1], previous[2])
            continue
        if second in T08_CONTINUATIONS:
            sub += second
            if previous is not None:
                previous = (previous[0], sub, previous[2])
            continue
        if previous is not None:
            yield previous
        if first:
            account, sub = first, ""
            previous = (account, "", row)
        elif second:
            sub = second
            previous = (account, sub, row)
        else:
            previous = None
    if previous is not None:
        yield previous


def parse_t09(book, where: str) -> pd.DataFrame:
    """第9表から、エネルギー関係の特別会計の項ごとの歳出を読む。"""
    if T09_SHEET not in book.sheetnames:
        raise MofFiscalStatsFormatError(f"{where} にシート「{T09_SHEET}」がない。")
    rows = sheet_rows(book, T09_SHEET)
    what = f"{where} のシート「{T09_SHEET}」"
    data: dict[tuple[str, str, str], list[float]] = {}
    columns: list[tuple[int, pd.Period, str]] | None = None
    account = sub = section = ""
    for row in rows:
        first, second = norm(cell(row, 0)), norm(cell(row, 1))
        if first.endswith("特別会計") and first.removesuffix("特別会計"):
            account, sub, section = first.removesuffix("特別会計"), "", ""
            continue
        if account not in ENERGY_ACCOUNTS:
            continue
        if first == "年度項目":
            found = t09_columns(row, what)
            if columns is not None and found != columns:
                raise MofFiscalStatsFormatError(f"{what} の {account} の年度の見出しが、ほかの特別会計と食い違う。")
            columns = found
        elif first.startswith("(注)"):
            account = ""
        elif first.endswith("勘定") or first.endswith("勘定)"):
            sub, section = first.strip("()"), ""
        elif first in ("歳入", "歳出"):
            section = first
        elif section == "歳出" and second and columns is not None:
            key = (account, sub, second)
            if key in data:
                raise MofFiscalStatsFormatError(f"{what} の {account}・{sub}・{second} が重なっている。")
            data[key] = [number(cell(row, c), f"{what} の {y}({k})の {account}・{sub}・{second}") for c, y, k in columns]

    found_accounts = {k[0] for k in data}
    missing = [a for a in ENERGY_ACCOUNTS if a not in found_accounts]
    if columns is None or missing:
        raise MofFiscalStatsFormatError(f"{what} に {', '.join(missing) or '年度の見出し'} がない。")
    settlements = [y for _, y, k in columns if k == SETTLEMENT]
    check_last(settlements, where)
    if [(y, k) for _, y, k in columns if k != SETTLEMENT] != [
        (LAST_SETTLEMENT + 1, SUPPLEMENTARY),
        (LAST_SETTLEMENT + 2, INITIAL),
    ]:
        raise MofFiscalStatsFormatError(f"{what} の予算の列が、2025年度の補正予算と2026年度の当初予算でない。")
    index = pd.MultiIndex.from_tuples([(y, k) for _, y, k in columns], names=["year", "kind"])
    frame = pd.DataFrame(data, index=index)
    frame.columns = pd.MultiIndex.from_tuples(list(frame.columns), names=["account", "sub_account", "item"])
    return frame.astype(float)


def t09_columns(row: list, what: str) -> list[tuple[int, pd.Period, str]]:
    """第9表の年度の見出しの行を、(列の位置, 年度, 区分) の並びにする。"""
    result: list[tuple[int, pd.Period, str]] = []
    era: str | None = None
    for index in range(4, len(row)):
        label = norm(cell(row, index))
        if not label:
            continue
        year, era = fiscal_year(label, era, what)
        kind = KINDS[YEAR_LABEL.match(label)[4] or ""]
        if result and year != result[-1][1] + 1:
            raise MofFiscalStatsFormatError(f"{what} の年度が途切れている({result[-1][1]} の次が {year})。")
        result.append((index, year, kind))
    return result


def year_columns(labels: list, kinds: list, what: str) -> list[tuple[int, pd.Period]]:
    """第8表の年度の見出しを、(歳入の列の位置, 年度) の並びにする。歳出はその右の列。"""
    result: list[tuple[int, pd.Period]] = []
    era: str | None = None
    for index in range(3, len(labels)):
        label = norm(cell(labels, index))
        if not label:
            continue
        year, era = fiscal_year(label, era, what)
        if (norm(cell(kinds, index)), norm(cell(kinds, index + 1))) != ("歳入", "歳出"):
            raise MofFiscalStatsFormatError(f"{what} の {year} の列が歳入・歳出の順でない。")
        if result and year != result[-1][1] + 1:
            raise MofFiscalStatsFormatError(f"{what} の年度が途切れている({result[-1][1]} の次が {year})。")
        result.append((index, year))
    if not result:
        raise MofFiscalStatsFormatError(f"{what} に年度の見出しがない。")
    return result


def fiscal_year(label: str, era: str | None, what: str) -> tuple[pd.Period, str]:
    """年度の見出し(「平成６年度」「16」「令和元年度」「7(補正予算)」など)を、西暦の年度にする。

    元号のない見出しは、その前の見出しの元号の年とみなす。
    """
    match = YEAR_LABEL.match(label)
    if match is None or (match[1] is None and era is None):
        raise MofFiscalStatsFormatError(f"{what} の年度の見出し「{label}」が読めない。")
    era = match[1] or era
    number_ = 1 if match[2] == "元" else int(match[2])
    return pd.Period(str(ERAS[era] + number_), "Y"), era


def check_last(years: list[pd.Period], where: str) -> None:
    if not years or years[-1] != LAST_SETTLEMENT:
        last = years[-1] if years else "なし"
        raise MofFiscalStatsFormatError(
            f"{where} の決算の最後の年度が {last} で、版({VERSION})と食い違う。"
        )


def sheet_rows(book, sheet: str) -> list[list]:
    return [list(r) for r in book[sheet].iter_rows(values_only=True)]


def cell(row: list, index: int):
    return row[index] if index < len(row) else None


def norm(value) -> str:
    """全角の英数字・記号を半角にし、空白と改行を除く。"""
    return "" if value is None else re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value)))


def number(value, what: str, empty_is_missing: bool = False) -> float:
    if value is None and empty_is_missing:
        return float("nan")
    if isinstance(value, bool):
        raise MofFiscalStatsFormatError(f"{what} の値「{value}」が数値でない。")
    if isinstance(value, (int, float)):
        return float(value)
    text = norm(value)
    if text in MISSING:
        return float("nan")
    raise MofFiscalStatsFormatError(f"{what} の値「{value}」が数値でも値のない印でもない。")
