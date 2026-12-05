"""run.toml を読み、固定の形にまとめる(README 3章 run_config/)。

読むのは main.py だけとし、main.py はここで読んだ値を、数値や core の型として application と
adapters に渡す。ここで作る型(RunConfig など)を内側の層へそのまま渡さない。内側の層が
run_config に依存しないようにするため。
"""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.scenario import Category

REPO_ROOT = Path(__file__).resolve().parents[2]
"""リポジトリの根。[paths] の相対パスは、ここから解決する。"""

DEFAULT_PATH = Path(__file__).with_name("run.toml")


@dataclass(frozen=True)
class Paths:
    """データと結果の置き場所(どれも絶対パス)。"""

    raw: Path
    processed: Path
    scenarios: Path
    results: Path


@dataclass(frozen=True)
class McmcSettings:
    """MCMC の設定(7.4.3、7.4.4)。取り出す組の数は chains × draws。

    Attributes:
        chains: 別々の出発点から走らせる MCMC の本数。収束の確認に用いる。
        draws: 1本あたりに取り出すパラメータの組の数。
        tune: 1本あたりのウォームアップの回数。
        seed: 乱数の種。将来の誤差の種もここから作る。
    """

    chains: int
    draws: int
    tune: int
    seed: int


@dataclass(frozen=True)
class Sensitivity:
    """感度分析で替える値。

    Attributes:
        shares_low, shares_high: 区分ごとの官の負担割合の低め・高め(5章)。
        first_weight, last_weight: 官の投資を前の年度に厚くする場合の重み(5章 感度分析の3.)。
        supplementary_ratios: 2026年度の科学技術振興費の当初予算に掛ける「補正予算÷当初予算」の
            倍率。2026年度に補正予算があった場合に足す額を求める(5章 感度分析の4.)。
        reference_elasticities: 推定値と比べる税収弾性値(政府の試算の1.2と、1.0。7.6節)。
        elasticity_interval: 推定した税収弾性値の信頼区間の幅。両端を用いる(7.6節)。
    """

    shares_low: Mapping[Category, float]
    shares_high: Mapping[Category, float]
    first_weight: float
    last_weight: float
    supplementary_ratios: tuple[float, ...]
    reference_elasticities: tuple[float, ...]
    elasticity_interval: float


@dataclass(frozen=True)
class RunConfig:
    """run.toml の中身。"""

    paths: Paths
    mcmc_validate: McmcSettings
    mcmc_forecast: McmcSettings
    sensitivity: Sensitivity


def load(path: Path = DEFAULT_PATH) -> RunConfig:
    """run.toml を読む。書き間違いや決まりに合わない値があれば ValueError にする。"""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    _check_keys(raw, {"paths", "mcmc", "sensitivity"}, "")
    mcmc = raw["mcmc"]
    _check_keys(mcmc, {"validate", "forecast"}, "mcmc")
    return RunConfig(
        paths=_paths(raw["paths"]),
        mcmc_validate=_mcmc(mcmc["validate"], "mcmc.validate"),
        mcmc_forecast=_mcmc(mcmc["forecast"], "mcmc.forecast"),
        sensitivity=_sensitivity(raw["sensitivity"]),
    )


def _check_keys(table: Mapping[str, Any], expected: set[str], where: str) -> None:
    """項目に過不足がないことを確かめる。知らない項目は書き間違いとみなす。"""
    unknown = set(table) - expected
    missing = expected - set(table)
    if unknown or missing:
        raise ValueError(
            f"[{where or '最上位'}] の項目が合わない。知らない項目：{sorted(unknown)}、"
            f"足りない項目：{sorted(missing)}"
        )


def _paths(table: Mapping[str, Any]) -> Paths:
    _check_keys(table, {"raw", "processed", "scenarios", "results"}, "paths")
    return Paths(**{k: REPO_ROOT / v for k, v in table.items()})


def _mcmc(table: Mapping[str, Any], where: str) -> McmcSettings:
    _check_keys(table, {"chains", "draws", "tune", "seed"}, where)
    for key in ("chains", "draws", "tune"):
        if not _is_int(table[key]) or table[key] < 1:
            raise ValueError(f"[{where}] {key} は正の整数とする：{table[key]}")
    if not _is_int(table["seed"]) or table["seed"] < 0:
        raise ValueError(f"[{where}] seed は0以上の整数とする：{table['seed']}")
    return McmcSettings(**table)


def _shares(table: Mapping[str, Any], where: str) -> dict[Category, float]:
    _check_keys(table, {c.value for c in Category}, where)
    shares = {Category(name): float(value) for name, value in table.items()}
    for category, value in shares.items():
        if not 0 <= value <= 1:
            raise ValueError(f"[{where}] {category.value} の割合は0〜1とする：{value}")
    return shares


def _sensitivity(table: Mapping[str, Any]) -> Sensitivity:
    _check_keys(table, {"shares", "front_loaded", "supplementary", "tax_elasticity"}, "sensitivity")
    shares = table["shares"]
    _check_keys(shares, {"low", "high"}, "sensitivity.shares")
    low = _shares(shares["low"], "sensitivity.shares.low")
    high = _shares(shares["high"], "sensitivity.shares.high")
    for category in Category:
        if low[category] > high[category]:
            raise ValueError(f"{category.value} の割合が、低めの方が高めより大きい")

    front = table["front_loaded"]
    _check_keys(front, {"first_weight", "last_weight"}, "sensitivity.front_loaded")
    first, last = float(front["first_weight"]), float(front["last_weight"])
    # core.scenario.allocation_weights と同じ決まり。実行の途中で止まらないよう、読むときに確かめる
    if not np.isclose((first + last) / 2, 1.0):
        raise ValueError("前の年度に厚くする重みの平均が1にならない(累計額が変わってしまう)")

    supplementary = table["supplementary"]
    _check_keys(supplementary, {"ratios"}, "sensitivity.supplementary")
    ratios = tuple(float(r) for r in supplementary["ratios"])
    if not ratios or any(r <= 0 for r in ratios):
        raise ValueError(f"補正予算の倍率は1つ以上の正の値とする：{ratios}")

    tax = table["tax_elasticity"]
    _check_keys(tax, {"reference", "interval"}, "sensitivity.tax_elasticity")
    interval = float(tax["interval"])
    if not 0 < interval < 1:
        raise ValueError(f"信頼区間の幅は0〜1の間とする：{interval}")

    return Sensitivity(
        shares_low=low,
        shares_high=high,
        first_weight=first,
        last_weight=last,
        supplementary_ratios=ratios,
        reference_elasticities=tuple(float(e) for e in tax["reference"]),
        elasticity_interval=interval,
    )


def _is_int(value: Any) -> bool:
    # TOML の true/false は Python の bool で、bool は int の一種であるため除く
    return isinstance(value, int) and not isinstance(value, bool)
