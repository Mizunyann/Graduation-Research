"""data/scenarios/ の読み書き(README 3章 data/scenarios/)。

- exogenous.csv：外生変数の予測期間の値。索引の列は quarter(2026Q3 の形)、列名は変数の名前。
- treatment.csv：処置変数の値の内訳。索引の列は quarter と variable、値の列は extension と addon。
- addon_annual.csv：上乗せ分の年度ごとの額(兆円)。索引の列は fiscal_year、列名は処置変数の名前。
- CSV の値は丸めずに書き、欠けた値があれば書く前に止める。読むときにファイルがなければ、
  scenarios を先に実行するよう示して止まる。
- tax_elasticity.json：税収弾性値 e0, e1 の推定の結果と、2025年度の T/Y(Research-Spec.md 7.6節)。
  forecast・sensitivity が読み、report が回帰の表にする。推定の後に足した確かめの結果も checks に書く。値は丸めない。
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from core.period import QUARTER_FREQ

EXOGENOUS = "exogenous.csv"
TREATMENT = "treatment.csv"
ADDON_ANNUAL = "addon_annual.csv"
TAX_ELASTICITY = "tax_elasticity.json"
TREATMENT_COLUMNS = ("extension", "addon")


def write_exogenous(directory: Path, table: pd.DataFrame) -> None:
    out = table.copy()
    out.index = out.index.astype(str)
    _write_csv(out, directory / EXOGENOUS, ["quarter"])


def read_exogenous(directory: Path) -> pd.DataFrame:
    table = _read_csv(directory / EXOGENOUS, ["quarter"])
    table.index = pd.PeriodIndex(table.index, freq=QUARTER_FREQ)
    table.index.name = None
    return table


def write_treatment(directory: Path, table: pd.DataFrame) -> None:
    if tuple(table.columns) != TREATMENT_COLUMNS:
        raise ValueError(f"{TREATMENT} の列が {TREATMENT_COLUMNS} でない：{list(table.columns)}")
    out = table.copy()
    out.index = out.index.set_levels(out.index.levels[0].astype(str), level=0)
    _write_csv(out, directory / TREATMENT, ["quarter", "variable"])


def read_treatment(directory: Path) -> pd.DataFrame:
    """行は (quarter, variable)。quarter は四半期の Period。"""
    path = directory / TREATMENT
    table = _read_csv(path, ["quarter", "variable"])
    if tuple(table.columns) != TREATMENT_COLUMNS:
        raise ValueError(f"{path} の列が想定と食い違う：{list(table.columns)}")
    quarters = pd.PeriodIndex(table.index.get_level_values("quarter"), freq=QUARTER_FREQ)
    table.index = pd.MultiIndex.from_arrays(
        [quarters, table.index.get_level_values("variable")], names=["quarter", "variable"]
    )
    return table


def write_addon_annual(directory: Path, table: pd.DataFrame) -> None:
    _write_csv(table, directory / ADDON_ANNUAL, ["fiscal_year"])


def read_addon_annual(directory: Path) -> pd.DataFrame:
    return _read_csv(directory / ADDON_ANNUAL, ["fiscal_year"])


def write_tax_elasticity(directory: Path, record: Mapping[str, object]) -> None:
    """税収弾性値の推定の結果を上書きする。欠けた値(NaN)があれば書く前に止める。"""
    if _has_nan(record):
        raise ValueError(f"{TAX_ELASTICITY} に書く値に欠けた値がある")
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    (directory / TAX_ELASTICITY).write_text(text + "\n", encoding="utf-8")


def read_tax_elasticity(directory: Path) -> dict:
    path = directory / TAX_ELASTICITY
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に scenarios 段階を実行すること。")
    return json.loads(path.read_text(encoding="utf-8"))


def _has_nan(value: object) -> bool:
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, Mapping):
        return any(_has_nan(v) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_has_nan(v) for v in value)
    return False


def _write_csv(table: pd.DataFrame, path: Path, index_label: list[str]) -> None:
    if table.isna().any().any():
        raise ValueError(f"{path.name} に書く表に欠けた値がある")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index_label=index_label)


def _read_csv(path: Path, index_col: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に scenarios 段階を実行すること。")
    table = pd.read_csv(path, index_col=index_col)
    if table.isna().any().any():
        raise ValueError(f"{path} に欠けた値がある")
    return table
