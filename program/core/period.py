"""四半期と年度の決まり(Research-Spec.md 3章「周期の統一」、5章)。

四半期は暦年で区切り(1〜3月がQ1)、pandas の Period(freq="Q-DEC")で表す。
年度 t は t年4月〜t+1年3月、すなわち t年Q2〜t+1年Q1 とする。

pandas の年度の区切り(freq="Y-MAR")は、年度を終わる年で名付ける(2026年4月〜2027年3月が
2027年度)ため、日本の年度と1年ずれる。そのため年度の決まりはここで定める。
研究で用いる具体的な期間は timeline に置く。
"""

import pandas as pd

QUARTER_FREQ = "Q-DEC"


def quarter(label: str | pd.Period) -> pd.Period:
    """"2026Q3" のような表記(または四半期の値)から四半期を作る。"""
    return pd.Period(label, freq=QUARTER_FREQ)


def quarters(start: str | pd.Period, end: str | pd.Period) -> pd.PeriodIndex:
    """start から end まで(両端を含む)の四半期。"""
    return pd.period_range(quarter(start), quarter(end), freq=QUARTER_FREQ)


def fiscal_year(q: pd.Period) -> int:
    """四半期が入る年度。Q1 は前の年の年度に入る。"""
    _check_quarter(q)
    return q.year if q.quarter >= 2 else q.year - 1


def fiscal_years(index: pd.PeriodIndex) -> pd.Index:
    """四半期の並びの、それぞれが入る年度。年度ごとに集める処理に用いる。"""
    if index.freqstr != QUARTER_FREQ:
        raise ValueError(f"四半期({QUARTER_FREQ})の並びに限る：{index.freqstr}")
    years = index.year - (index.quarter == 1)
    return pd.Index(years, name="fiscal_year")


def fiscal_year_quarters(fy: int) -> pd.PeriodIndex:
    """年度 fy の4つの四半期(fy年Q2〜fy+1年Q1)。"""
    return quarters(f"{fy}Q2", f"{fy + 1}Q1")


def _check_quarter(q: pd.Period) -> None:
    if q.freqstr != QUARTER_FREQ:
        raise ValueError(f"四半期({QUARTER_FREQ})に限る：{q}")
