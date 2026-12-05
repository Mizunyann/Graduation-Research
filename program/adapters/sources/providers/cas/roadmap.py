"""官民投資ロードマップ(Research-Spec.md 8章の11.)。

シナリオBの上乗せ分(仕様書5章、5.1節)に用いる、製品・技術ごとの官民投資額を読む。版は2026年7月21日の
ロードマップに固定する。2026年6月24日の官民投資額の資料は、値を読まず判断の根拠として参照するだけなので
取得せず、仕様書10.1節の3.に出典として載せる。

- rm2026：ロードマップ本体の PDF(324ページ)。根拠として残すだけで、load では読まない。
- investment：ロードマップから手で書き写した CSV。製品・技術ごとに1行で、2つの分野に出てくる製品・技術は
  両方の行を、額の示されていない製品・技術(艦艇、LNG運搬船)は額と年度を空にした行を置く。名前は仕様書5.1節の
  表記とし、page にロードマップの PDF のページ番号(1から数える)を書いて元の記述をたどれるようにする。

load は investment をそのまま返す。重複を1回だけ数える、額のないものを除く、区分の一覧と突き合わせるのは
core/scenario.py の側で行う。
"""

import pandas as pd

from ...base import FileSource, Manual, RemotePdf

VERSION = "2026年7月21日"
ROADMAP_URL = "https://www.cas.go.jp/jp/seisaku/nipponseichosenryaku/pdf/rm2026.pdf"
INVESTMENT = "investment"
COLUMNS = ["field", "name", "amount", "end_fiscal_year", "page"]


class RoadmapFormatError(ValueError):
    """手で置いた CSV が、想定した形になっていない。"""


class RoadmapSource(FileSource):
    """官民投資ロードマップの官民投資額。"""

    name = "roadmap"
    items = {
        "rm2026": RemotePdf(
            file="rm2026.pdf",
            url=ROADMAP_URL,
            version=VERSION,
            markers=("官民投資ロードマップ", "2026年7月21日"),
        ),
        INVESTMENT: Manual(file="investment.csv", url=ROADMAP_URL, version=VERSION),
    }

    def load(self, key: str) -> pd.DataFrame:
        """手で書き写した CSV を読む。

        Returns:
            行は CSV の並びのまま。列は field・name(文字列)、amount(兆円の float。示されていなければ NaN)、
            end_fiscal_year(年度の Int64。示されていなければ <NA>)、page(int)。

        Raises:
            ValueError: key が investment でない(PDF は読まない)。
            RoadmapFormatError: 列の見出しが想定と食い違う、分野か名前が空、(分野, 名前) の行が2つ以上ある、
                額と年度の片方だけが空、額・年度・ページが数値でない場合。
        """
        if key != INVESTMENT:
            raise ValueError(f"{self.name} の {key} は根拠として残す PDF で、load では読まない。")
        path = self.path(key)
        return parse(path, f"{path}")


def parse(path, where: str) -> pd.DataFrame:
    """書き写した CSV から、官民投資額の表を作る。"""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != COLUMNS:
        raise RoadmapFormatError(f"{where} の列の見出しが {list(raw.columns)} で、{COLUMNS} でない。")
    raw = raw.apply(lambda column: column.str.strip())

    for index, row in raw.iterrows():
        line = index + 2  # 見出しの行と、1から数える分
        if not row["field"] or not row["name"]:
            raise RoadmapFormatError(f"{where} の {line} 行目の分野か名前が空。")
        if bool(row["amount"]) != bool(row["end_fiscal_year"]):
            raise RoadmapFormatError(
                f"{where} の {line} 行目({row['field']}, {row['name']})は、額と年度の片方だけが空。"
            )
    duplicated = raw[raw.duplicated(["field", "name"], keep=False)]
    if not duplicated.empty:
        keys = sorted(set(zip(duplicated["field"], duplicated["name"])))
        raise RoadmapFormatError(f"{where} に、同じ(分野, 名前)の行が2つ以上ある：{keys}")

    frame = raw[["field", "name"]].copy()
    frame["amount"] = number(raw, "amount", float, where)
    frame["end_fiscal_year"] = number(raw, "end_fiscal_year", int, where).astype("Int64")
    frame["page"] = number(raw, "page", int, where).astype(int)
    return frame


def number(raw: pd.DataFrame, column: str, kind: type, where: str) -> pd.Series:
    """列を数値に直す。空の欄は欠損値にする。"""
    values: list = []
    for index, text in raw[column].items():
        if not text:
            if column == "page":
                raise RoadmapFormatError(f"{where} の {index + 2} 行目のページが空。")
            values.append(None)
            continue
        try:
            values.append(kind(text))
        except ValueError:
            raise RoadmapFormatError(f"{where} の {index + 2} 行目の {column}「{text}」が数値でない。") from None
    return pd.Series(values, index=raw.index, dtype=float if kind is float else object)
