"""季節調整(X-13ARIMA-SEATS。Research-Spec.md 3章「季節調整」)。

statsmodels の x13_arima_analysis を通して、PATH 上の x13as(post_create.sh が入れる)を呼ぶ。
ARIMA モデルの型、対数をとるかどうか、外れ値は、いずれも X-13ARIMA-SEATS の自動の選択に任せる
(statsmodels の既定の設定)。選ばれた結果と QS検定の p 値は、x13as が出す文から読み取る。
"""

import re
import warnings

import pandas as pd
from statsmodels.tsa.x13 import x13_arima_analysis

from application.ports import SeasonalAdjustment
from core.period import QUARTER_FREQ


class X13OutputError(RuntimeError):
    """x13as の出力の文が想定した形でない。"""


def x13(series: pd.Series) -> SeasonalAdjustment:
    """四半期の系列に X-13ARIMA-SEATS をかける。

    Args:
        series: 四半期(freq="Q-DEC")の PeriodIndex の、欠けのない元の水準の系列。

    Returns:
        季節調整済みの系列(索引は受け取ったものと同じ)と、QS検定の p 値・自動で選ばれた結果。
    """
    index = series.index
    if not isinstance(index, pd.PeriodIndex) or index.freqstr != QUARTER_FREQ:
        raise ValueError(f"{series.name}: 四半期の PeriodIndex の系列に限る")
    if series.isna().any():
        raise ValueError(f"{series.name}: 欠けた値がある")
    endog = pd.Series(series.to_numpy(dtype=float), index=index.to_timestamp(how="end").normalize())
    with warnings.catch_warnings():
        # 自動の選択で外れ値を検出したときなどの注意。結果は文から読み取って記録する
        warnings.simplefilter("ignore")
        result = x13_arima_analysis(endog)
    adjusted = pd.Series(result.seasadj.to_numpy(), index=index, name=series.name)
    text = result.results
    return SeasonalAdjustment(
        adjusted=adjusted,
        qs_pvalue=parse_qs_pvalue(text),
        arima_model=parse_arima_model(text),
        log_transform=parse_log_transform(text),
        outliers=parse_outliers(text),
    )


def parse_qs_pvalue(text: str) -> float:
    """「QS statistic for seasonality:」(全期間)の表の、原系列(Original Series)の p 値。

    直近96期の表(「QS statistic for seasonality (starting …):」)は用いない。
    """
    match = re.search(
        r"^\s*QS statistic for seasonality:\s*\n\s*Original Series\s+[\d.]+\s+\(P-Value\s*=\s*([\d.]+)\)",
        text,
        flags=re.MULTILINE,
    )
    if match is None:
        raise X13OutputError("QS検定(原系列・全期間)の p 値が見つからない")
    return float(match.group(1))


def parse_arima_model(text: str) -> str:
    """最終的に用いた ARIMA モデルの型(「ARIMA Model:」の行)。"""
    models = set(re.findall(r"^\s*ARIMA Model:\s+(\S.*?)\s*$", text, flags=re.MULTILINE))
    if len(models) != 1:
        raise X13OutputError(f"ARIMA モデルの型が1つに決まらない：{sorted(models)}")
    return models.pop()


def parse_log_transform(text: str) -> bool:
    """対数をとるかどうかの自動の判定(「AICC … prefers log / no transformation」の行)。"""
    found = set(re.findall(r"prefers (log|no) transformation", text))
    if len(found) != 1:
        raise X13OutputError(f"対数をとるかどうかの判定が1つに決まらない：{sorted(found)}")
    return found.pop() == "log"


def parse_outliers(text: str) -> tuple[str, ...]:
    """自動で検出された外れ値(「Automatically Identified Outliers」の表)。なければ空。"""
    block = re.search(r"Automatically Identified Outliers\s*\n((?:[ \t]+[A-Z]{2}\d{4}\.\d[^\n]*\n)+)", text)
    if block is None:
        return ()
    return tuple(re.findall(r"^\s+([A-Z]{2}\d{4}\.\d)\s", block.group(1), flags=re.MULTILINE))
