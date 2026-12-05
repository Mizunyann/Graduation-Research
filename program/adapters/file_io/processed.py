"""data/processed/ の読み書き(README 3章 data/processed/)。

- levels.csv・model.csv：索引の列は quarter(1994Q1 の形)、列名は変数の名前。値は丸めずに書き、
  欠けた値があれば書く前にエラーにする。
- seasonal.csv：索引の列は variable。X-13ARIMA-SEATS を走らせなかった変数は、
  QS検定の p 値と自動の選択の結果の欄が空になる(欠けではなく、当てはまらない)。
- excluded_components.csv：構成要素を合成するときに値がなく外した構成要素とその重み。1行が(変数, 構成要素, 四半期)。
"""

from pathlib import Path

import pandas as pd

from application.preprocess import EXCLUDED_COLUMNS, SEASONAL_COLUMNS, Processed
from core.period import QUARTER_FREQ

LEVELS = "levels.csv"
MODEL = "model.csv"
SEASONAL = "seasonal.csv"
EXCLUDED = "excluded_components.csv"


def write_processed(processed: Processed, directory: Path) -> None:
    """4つのファイルを上書きする。どれかに欠けがあれば、1つも書かない。"""
    for name, table in ((LEVELS, processed.levels), (MODEL, processed.model), (EXCLUDED, processed.excluded)):
        if table.isna().any().any():
            raise ValueError(f"{name} に書く表に欠けた値がある")
    directory.mkdir(parents=True, exist_ok=True)
    _write_quarterly(processed.levels, directory / LEVELS)
    _write_quarterly(processed.model, directory / MODEL)
    processed.seasonal.to_csv(directory / SEASONAL, index_label="variable")
    excluded = processed.excluded.assign(quarter=processed.excluded["quarter"].astype(str))
    excluded.to_csv(directory / EXCLUDED, index=False)


def read_levels(directory: Path) -> pd.DataFrame:
    return _read_quarterly(directory / LEVELS)


def read_model(directory: Path) -> pd.DataFrame:
    return _read_quarterly(directory / MODEL)


def read_seasonal(directory: Path) -> pd.DataFrame:
    path = _existing(directory / SEASONAL)
    table = pd.read_csv(path, index_col="variable", dtype={"arima_model": str, "outliers": str})
    if tuple(table.columns) != SEASONAL_COLUMNS:
        raise ValueError(f"{path} の列が想定と食い違う：{list(table.columns)}")
    table.index.name = None
    return table


def read_excluded(directory: Path) -> pd.DataFrame:
    path = _existing(directory / EXCLUDED)
    table = pd.read_csv(path, dtype={"variable": str, "component": str, "quarter": str})
    if tuple(table.columns) != EXCLUDED_COLUMNS:
        raise ValueError(f"{path} の列が想定と食い違う：{list(table.columns)}")
    if table.isna().any().any():
        raise ValueError(f"{path} に欠けた値がある")
    table["quarter"] = pd.PeriodIndex(table["quarter"], freq=QUARTER_FREQ)
    return table


def _write_quarterly(table: pd.DataFrame, path: Path) -> None:
    out = table.copy()
    out.index = out.index.astype(str)
    out.to_csv(path, index_label="quarter")


def _read_quarterly(path: Path) -> pd.DataFrame:
    table = pd.read_csv(_existing(path), index_col="quarter")
    table.index = pd.PeriodIndex(table.index, freq=QUARTER_FREQ)
    table.index.name = None
    if table.isna().any().any():
        raise ValueError(f"{path} に欠けた値がある")
    return table


def _existing(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に preprocess 段階を実行すること。")
    return path
