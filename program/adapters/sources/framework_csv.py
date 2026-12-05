"""既存の投資の枠組みの額を書き写した CSV(framework.csv)の読み方。cas_gx と cao_taisaku が共通に使う。

シナリオBの上乗せ分から差し引く既存の枠組みの額(Research-Spec.md 5章の上乗せ分の作り方の5.)を、閣議決定の
本文から1行に書き写したもの。列は次のとおり。

- name：枠組みの名前。core/scenario.py の FRAMEWORK_SCOPES の名前と一致させる。
- amount：枠組み全体の額(兆円)。
- years：枠組みの年数。
- amount_page・years_page：額と年数が書かれた、PDF のページ番号(1から数える)。
"""

from pathlib import Path

import pandas as pd

COLUMNS = ["name", "amount", "years", "amount_page", "years_page"]


class FrameworkFormatError(ValueError):
    """手で置いた CSV が、想定した形になっていない。"""


def parse(path: Path, where: str) -> pd.DataFrame:
    """書き写した CSV を読む。

    Returns:
        1行の表。列は name(文字列)、amount(兆円の float)、years・amount_page・years_page(int)。

    Raises:
        FrameworkFormatError: 列の見出しが想定と食い違う、行が1行でない、名前が空、額・年数・ページが
            空か数値でない場合。
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != COLUMNS:
        raise FrameworkFormatError(f"{where} の列の見出しが {list(raw.columns)} で、{COLUMNS} でない。")
    if len(raw) != 1:
        raise FrameworkFormatError(f"{where} の行が {len(raw)} 行で、1行でない。")
    row = raw.iloc[0].str.strip()
    if not row["name"]:
        raise FrameworkFormatError(f"{where} の名前が空。")
    values: dict[str, object] = {"name": row["name"]}
    for column in COLUMNS[1:]:
        kind = float if column == "amount" else int
        try:
            values[column] = kind(row[column])
        except ValueError:
            raise FrameworkFormatError(f"{where} の {column}「{row[column]}」が空か数値でない。") from None
    return pd.DataFrame([values], columns=COLUMNS)
