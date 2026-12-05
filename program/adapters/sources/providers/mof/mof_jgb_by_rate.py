"""財務省「普通国債の利率別現在額と残高合計に占める割合(令和8年3月末)及び利率加重平均」(Research-Spec.md 8章の16.)。

平均利率の置き換わりの速さ φ(仕様書6.5.3節)に用いる、2025年度末(2026年3月末)の普通国債の残高(合計)と、
そのうち割引国債(無利子の分)の残高を読む。2024年度末までは国債統計年報の表12(mof_yearbook)から読み、
同じ形の表である。PDF は毎年同じ URL のまま新しい年度末の表に替わるため、版は令和8年3月末に固定する。

- zandaka04：PDF(1ページ)。根拠として残すだけで、load では読まない。
- outstanding：PDF の合計と無利子を、手で書き写した CSV。列は fiscal_year・total・non_interest(億円)。

load は outstanding を、元の単位(億円)のまま返す。千円の年報とそろえるのは使う側で行う。
"""

import pandas as pd

from ...base import FileSource, Manual, RemotePdf

VERSION = "令和8年3月末"
URL = "https://www.mof.go.jp/jgbs/reference/appendix/zandaka04.pdf"
OUTSTANDING = "outstanding"
COLUMNS = ["fiscal_year", "total", "non_interest"]
NAMES = {"total": "合計", "non_interest": "無利子"}
"""CSV の列 → load の列(国債統計年報の表12と同じ名前)。"""
YEAR = pd.Period("2025", "Y")
"""令和8年3月末が年度末にあたる年度。"""


class MofJgbByRateFormatError(ValueError):
    """手で置いた CSV が、想定した形になっていない。"""


class MofJgbByRateSource(FileSource):
    """普通国債の利率別現在額(令和8年3月末)。"""

    name = "mof_jgb_by_rate"
    items = {
        "zandaka04": RemotePdf(file="zandaka04.pdf", url=URL, version=VERSION, markers=("（令和8年3月末）",)),
        OUTSTANDING: Manual(file="outstanding.csv", url=URL, version=VERSION),
    }

    def load(self, key: str) -> pd.DataFrame:
        """手で書き写した CSV を読む。

        Returns:
            行は年度の PeriodIndex(freq="Y")で2025年度末の1行。列は 合計・無利子、値は億円の float。

        Raises:
            ValueError: key が outstanding でない(PDF は読まない)。
            MofJgbByRateFormatError: 列の見出しが想定と食い違う、行が1行でない、年度が版(2025年度末)と
                食い違う、額が空か数値でない場合。
        """
        if key != OUTSTANDING:
            raise ValueError(f"{self.name} の {key} は根拠として残す PDF で、load では読まない。")
        path = self.path(key)
        return parse(path, f"{path}")


def parse(path, where: str) -> pd.DataFrame:
    """書き写した CSV から、合計と無利子の表を作る。"""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != COLUMNS:
        raise MofJgbByRateFormatError(f"{where} の列の見出しが {list(raw.columns)} で、{COLUMNS} でない。")
    if len(raw) != 1:
        raise MofJgbByRateFormatError(f"{where} の行が {len(raw)} 行で、1行でない。")
    row = raw.iloc[0].str.strip()
    if row["fiscal_year"] != str(YEAR.year):
        raise MofJgbByRateFormatError(
            f"{where} の年度が「{row['fiscal_year']}」で、版({VERSION})の {YEAR} でない。"
        )
    values: dict[str, list[float]] = {}
    for column, name in NAMES.items():
        try:
            values[name] = [float(row[column])]
        except ValueError:
            raise MofJgbByRateFormatError(f"{where} の{name}「{row[column]}」が空か数値でない。") from None
    return pd.DataFrame(values, index=pd.PeriodIndex([YEAR], freq="Y"))
