"""results/forecast/ の読み書き(README 3章 results/forecast/)。

- fit.nc：推定の結果(FittedModel.to_dataset)。書いたファイルの sha256 を目印として返す。
- paths.nc：組・四半期・年度ごとの値(application.projection.project の Dataset)。
- summary.csv：要約。正である確率(p_positive)は差の行だけに入るため、この列だけは欠けた値を許す。
- bounds.csv：範囲の端に当たった経路の割合(日銀保有割合が下限・上限に当たった組、政策金利が推定期間の最小値を下回った組)。
- meta.json：目印と設定。欠けた値(NaN)があれば書く前に止める。
- drivers/：シナリオの差の要因別分解の表(forecast --drivers)と、用いた fit.nc の sha256 を書いた meta.json。
  表は write_driver_table・read_driver_table で、meta.json は write_meta・read_meta をそのフォルダに向けて読み書きする。
NetCDF は h5netcdf で書く。sensitivity が fit.nc を読むときも、ここの read_fit を使う。
report は paths.nc・summary.csv・bounds.csv・meta.json をここで読む。results/sensitivity/<場合>/ も同じ形のため、
同じ関数をそのフォルダに向けて使う。
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import xarray as xr

FIT = "fit.nc"
PATHS = "paths.nc"
SUMMARY = "summary.csv"
BOUNDS = "bounds.csv"
META = "meta.json"
ENGINE = "h5netcdf"
NULLABLE_SUMMARY_COLUMNS = ("p_positive",)


def sha256(path: Path) -> str:
    """ファイルの中身の sha256(16進の文字列)。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fit(directory: Path, dataset: xr.Dataset) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / FIT
    dataset.to_netcdf(path, engine=ENGINE)
    return sha256(path)


def read_fit(directory: Path) -> tuple[xr.Dataset, str]:
    """fit.nc を読み、(中身, sha256) を返す。"""
    path = directory / FIT
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に forecast 段階を実行すること。")
    return xr.load_dataset(path, engine=ENGINE), sha256(path)


def write_paths(directory: Path, dataset: xr.Dataset) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(directory / PATHS, engine=ENGINE)


def read_paths(directory: Path) -> xr.Dataset:
    """paths.nc を読む(report が、組ごとの値から表を作るのに使う)。"""
    return xr.load_dataset(_existing(directory / PATHS), engine=ENGINE)


def write_summary(directory: Path, table: pd.DataFrame) -> None:
    others = [c for c in table.columns if c not in NULLABLE_SUMMARY_COLUMNS]
    _write_csv(directory / SUMMARY, table, others)


def read_summary(directory: Path) -> pd.DataFrame:
    """summary.csv を読む。期は四半期(2026Q3)と年度(2027)が混ざるため、文字列のまま読む。"""
    table = pd.read_csv(_existing(directory / SUMMARY), dtype={"period": str})
    others = [c for c in table.columns if c not in NULLABLE_SUMMARY_COLUMNS]
    if table[others].isna().any().any():
        raise ValueError(f"{directory / SUMMARY} に欠けた値がある")
    return table


def write_bounds(directory: Path, table: pd.DataFrame) -> None:
    _write_csv(directory / BOUNDS, table, list(table.columns))


def read_bounds(directory: Path) -> pd.DataFrame:
    return pd.read_csv(_existing(directory / BOUNDS), dtype={"period": str})


DRIVER_NULLABLE_COLUMNS = ("addon_total", "per_yen")
"""VARだけの差が大きくなる理由の確かめの表のうち、欠けてよい列(処置変数でない要因の行には値がない)。"""

DRIVERS_DIR = "drivers"
"""シナリオの差の要因別分解の表を書くフォルダ(results/forecast/ の下)。"""


def write_driver_table(directory: Path, name: str, table: pd.DataFrame) -> None:
    """要因に分けた表を <name>.csv に書く(sensitivity の var_only_debt と forecast --drivers)。"""
    required = [c for c in table.columns if c not in DRIVER_NULLABLE_COLUMNS]
    _write_csv(directory / f"{name}.csv", table, required)


def read_driver_table(directory: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(_existing(directory / f"{name}.csv"))


def write_meta(directory: Path, meta: Mapping[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False)
    (directory / META).write_text(text + "\n", encoding="utf-8")


def read_meta(directory: Path) -> dict:
    path = directory / META
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に forecast 段階を実行すること。")
    return json.loads(path.read_text(encoding="utf-8"))


def _existing(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に forecast(感度分析なら sensitivity)段階を実行すること。")
    return path


def _write_csv(path: Path, table: pd.DataFrame, required: list[str]) -> None:
    if table[required].isna().any().any():
        raise ValueError(f"{path.name} に書く表に欠けた値がある")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
