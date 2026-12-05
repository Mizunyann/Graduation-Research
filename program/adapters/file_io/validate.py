"""results/validate/ の読み書き(README 3章 results/validate/)。

- scores.csv・diagnostics.csv・quantiles.csv：推定1回を終えるたびに行を書き足す。途中で止まっても、
  書き足した行から続きを回せるようにするため。値は丸めない。
- rejected_scores.csv・rejected_quantiles.csv・rejected_diagnostics.csv：発散があり、目標を上げて推定し直す前の回の行。
- paths/：テスト期間の起点ごとの予測分布の経路(NetCDF。git で管理しない)。
- fits/：テスト期間の起点ごとの推定の結果(FittedModel.to_dataset。NetCDF。git で管理しない)。
  外れの要因の確かめ(仕様書4章の5.)で、推定し直さずに要因分けと係数の要約をやり直すため。
- drivers.csv・driver_paths.csv・driver_coefficients.csv：外れの要因の確かめ(fits/ から求める)。
- selection.csv・selected.json・test_summary.csv：選んだ結果とテスト期間のまとめ。
- seeds/：種によるぶれ(validate --seed-spread)。種ごとのディレクトリ(seed11/ など。中の表は上と同じ形)と、
  候補 × 種の点数(spread.csv)、確かめの結果(check.json)。
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import xarray as xr

from application.validate import DRIVER_TABLES, TABLE_COLUMNS
from core.hyperparams import Hyperparams

SELECTION = "selection.csv"
SELECTED = "selected.json"
TEST_SUMMARY = "test_summary.csv"
PATHS = "paths"
FITS = "fits"
FIT_ENGINE = "h5netcdf"
SEEDS = "seeds"
SPREAD = "spread.csv"
CHECK = "check.json"

_TYPES = {"origin": str, "period_kind": str, "variable": str, "method": str, "fingerprint": str}


def fingerprint(model_csv: Path, settings: Mapping[str, object]) -> str:
    """用いたデータ(model.csv の sha256)と MCMC の基準の設定(run.toml)から作る目印。どちらかが違えば別の値になる。"""
    digest = hashlib.sha256(model_csv.read_bytes()).hexdigest()
    text = json.dumps({"model_csv": digest, **settings}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_table(directory: Path, name: str) -> pd.DataFrame:
    """書き足してきた表を読む。ファイルがなければ、列だけの空の表を返す。"""
    path = directory / name
    columns = list(TABLE_COLUMNS[name])
    if not path.exists():
        return pd.DataFrame(columns=columns)
    table = pd.read_csv(path, dtype={c: t for c, t in _TYPES.items() if c in columns})
    if list(table.columns) != columns:
        raise ValueError(f"{path} の列が想定と食い違う：{list(table.columns)}")
    return table


def append_table(directory: Path, name: str, rows: pd.DataFrame) -> None:
    """行を書き足す。ファイルがなければ、見出しの行から書く。"""
    columns = list(TABLE_COLUMNS[name])
    if list(rows.columns) != columns:
        raise ValueError(f"{name} に書き足す行の列が想定と食い違う：{list(rows.columns)}")
    if rows.isna().any().any():
        raise ValueError(f"{name} に書き足す行に欠けた値がある")
    path = directory / name
    directory.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def rewrite_table(directory: Path, name: str, rows: pd.DataFrame) -> None:
    """表を書き直す(途中で止まった回の行を除くとき)。"""
    directory.mkdir(parents=True, exist_ok=True)
    rows[list(TABLE_COLUMNS[name])].to_csv(directory / name, index=False)


def write_paths(directory: Path, origin: pd.Period, paths: xr.DataArray) -> None:
    """テスト期間の起点の経路を NetCDF で保存する。"""
    out = directory / PATHS
    out.mkdir(parents=True, exist_ok=True)
    paths.rename("paths").to_netcdf(out / f"test_{origin}.nc")


def read_paths(directory: Path, origin: pd.Period) -> xr.DataArray:
    """write_paths で保存した、テスト期間の起点の経路を読む。"""
    path = directory / PATHS / f"test_{origin}.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に validate 段階を実行すること。")
    return xr.load_dataarray(path)


def write_fit(directory: Path, origin: pd.Period, dataset: xr.Dataset) -> None:
    """テスト期間の起点の推定の結果を NetCDF で保存する。"""
    out = directory / FITS
    out.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(out / f"test_{origin}.nc", engine=FIT_ENGINE)


def read_fit(directory: Path, origin: pd.Period) -> xr.Dataset | None:
    """write_fit で保存した推定の結果を読む。なければ None を返す(validate --test-fits で作る)。"""
    path = directory / FITS / f"test_{origin}.nc"
    if not path.exists():
        return None
    return xr.load_dataset(path, engine=FIT_ENGINE)


def write_csv(directory: Path, name: str, table: pd.DataFrame) -> None:
    if table.isna().any().any():
        raise ValueError(f"{name} に書く表に欠けた値がある")
    directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(directory / name, index=False)


def read_csv(directory: Path, name: str) -> pd.DataFrame:
    """write_csv で書いた表(selection.csv、test_summary.csv)を読む。report が使う。"""
    path = directory / name
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に validate 段階を実行すること。")
    return pd.read_csv(path)


def write_selected(directory: Path, hyperparams: Hyperparams) -> None:
    """選んだハイパーパラメータ。forecast が読む。"""
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        {"p": hyperparams.p, "q_g": hyperparams.q_g, "lam": hyperparams.lam, "theta": hyperparams.theta},
        indent=2,
    )
    (directory / SELECTED).write_text(text + "\n", encoding="utf-8")


def read_selected(directory: Path) -> Hyperparams:
    path = directory / SELECTED
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に validate 段階を実行すること。")
    return Hyperparams(**json.loads(path.read_text(encoding="utf-8")))


def seed_directory(directory: Path, seed: int) -> Path:
    """種によるぶれを測るときの、1つの種の結果のディレクトリ。"""
    return directory / SEEDS / f"seed{seed}"


def write_check(directory: Path, check: Mapping[str, object]) -> None:
    """種によるぶれの確かめの結果(seeds/check.json)。"""
    out = directory / SEEDS
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(check, ensure_ascii=False, indent=2)
    (out / CHECK).write_text(text + "\n", encoding="utf-8")


def read_check(directory: Path) -> dict:
    """種によるぶれの確かめの結果(seeds/check.json)を読む。report が使う。"""
    path = directory / SEEDS / CHECK
    if not path.exists():
        raise FileNotFoundError(f"{path} がない。先に validate --seed-spread を実行すること。")
    return json.loads(path.read_text(encoding="utf-8"))


def clear(directory: Path) -> None:
    """これまでの結果をすべて消す(--restart)。validate が書くファイルだけを消す。

    種によるぶれ(seeds/)も消す。もとの種の結果から測る候補を決めるため、もとの結果を消すと使えなくなる。
    """
    for name in (*TABLE_COLUMNS, SELECTION, SELECTED, TEST_SUMMARY, *DRIVER_TABLES):
        (directory / name).unlink(missing_ok=True)
    for sub in (PATHS, FITS):
        if (directory / sub).exists():
            for file in (directory / sub).glob("test_*.nc"):
                file.unlink()
    seeds = directory / SEEDS
    if seeds.exists():
        for sub in seeds.glob("seed*"):
            for name in TABLE_COLUMNS:
                (sub / name).unlink(missing_ok=True)
            if sub.is_dir() and not any(sub.iterdir()):
                sub.rmdir()
        for name in (SPREAD, CHECK):
            (seeds / name).unlink(missing_ok=True)
