"""results/ の表(CSV)の書き出し(README 3章 results/)。

data/ と同じ決まりで書く：値は丸めず、欠けた値があれば書く前にエラーにする。
"""

from pathlib import Path

import pandas as pd


def write_csv(table: pd.DataFrame, path: Path, index_label: str) -> None:
    """表を上書きする。索引の列の名前は index_label とする。"""
    if table.isna().any().any():
        raise ValueError(f"{path.name} に書く表に欠けた値がある")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index_label=index_label)


def write_table(table: pd.DataFrame, path: Path) -> None:
    """論文の表の中身を、索引を付けずに上書きする(report が LaTeX の表と一緒に書く)。"""
    if table.isna().any().any():
        raise ValueError(f"{path.name} に書く表に欠けた値がある")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
