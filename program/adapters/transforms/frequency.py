"""四半期へのそろえ方(Research-Spec.md 2章の前処理の3.、3章「周期の統一」)。

変数のプラグイン(adapters/variables/)が、変数に合ったものを選んで呼ぶ。

- そろわない四半期(使う月が3つそろわない、四半期末の月の値がない)は欠損値にして返す。
  期間の途中の欠けを確かめるのは、application の preprocess が全期間でまとめて行う。
- 日次の系列の値のない日(祝日など)は欠損値のまま受け取り、平均から除く。
"""

import pandas as pd

from core.period import QUARTER_FREQ, fiscal_year_quarters, quarters


def quarterly_mean(series: pd.Series) -> pd.Series:
    """日次・月次の系列を、四半期の3か月の平均にする(価格・金利・指数)。

    日次の系列は、四半期のすべての日の値の平均とする(月の平均の平均ではない)。
    3つの月のどれかに値が1つもない四半期は欠損値にする。

    Args:
        series: 日次(freq="D")か月次(freq="M")の PeriodIndex の系列。

    Returns:
        四半期の系列。最初の値の四半期から最後の値の四半期まで、途切れなく並べる。
    """
    _check_freq(series, ("D", "M"))
    values = series.dropna()
    if values.empty:
        raise ValueError(f"{series.name}: 値が1つもない")
    months = values.index.asfreq("M")
    by_quarter = values.index.asfreq(QUARTER_FREQ)
    mean = values.groupby(by_quarter).mean()
    month_count = pd.Series(months, index=values.index).groupby(by_quarter).nunique()
    mean[month_count < 3] = float("nan")
    return _reindex_quarters(mean, series.name)


def quarter_end(series: pd.Series) -> pd.Series:
    """月末の残高の系列を、四半期末の月(3・6・9・12月)の値にする。

    Args:
        series: 月次(freq="M")の PeriodIndex の系列。

    Returns:
        四半期の系列。四半期末の月の値がない四半期は欠損値にする。
    """
    _check_freq(series, ("M",))
    values = series.dropna()
    if values.empty:
        raise ValueError(f"{series.name}: 値が1つもない")
    ends = values[values.index.month % 3 == 0]
    ends.index = ends.index.asfreq(QUARTER_FREQ)
    first = values.index[0].asfreq(QUARTER_FREQ)
    last = values.index[-1].asfreq(QUARTER_FREQ)
    return ends.reindex(quarters(first, last)).rename(series.name)


def annualized_to_quarterly(series: pd.Series) -> pd.Series:
    """年率換算の金額(四半期の金額の4倍)を4で割り、四半期の金額にする(3章)。

    Args:
        series: 四半期(freq="Q-DEC")の PeriodIndex の系列。
    """
    _check_freq(series, (QUARTER_FREQ,))
    return series / 4


def spread_fiscal_year(series: pd.Series) -> pd.Series:
    """年度の値の4分の1を、その年度の4つの四半期(Q2〜翌年Q1)に割り振る(6.4節の前処理の4.)。

    Args:
        series: 索引が年度(整数)の系列。年度は途切れなく古い順に並ぶものに限る。
    """
    years = _check_years(series)
    parts = [pd.Series(series[y] / 4, index=fiscal_year_quarters(y)) for y in years]
    return pd.concat(parts).rename(series.name)


def spread_calendar_year(series: pd.Series) -> pd.Series:
    """暦年の値の4分の1を、その年の4つの四半期(Q1〜Q4)に割り振る(6.4節)。

    Args:
        series: 索引が暦年(整数)の系列。年は途切れなく古い順に並ぶものに限る。
    """
    years = _check_years(series)
    parts = [pd.Series(series[y] / 4, index=quarters(f"{y}Q1", f"{y}Q4")) for y in years]
    return pd.concat(parts).rename(series.name)


def _check_freq(series: pd.Series, allowed: tuple[str, ...]) -> None:
    index = series.index
    if not isinstance(index, pd.PeriodIndex) or index.freqstr not in allowed:
        raise ValueError(f"{series.name}: 索引は {', '.join(allowed)} の PeriodIndex に限る")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError(f"{series.name}: 索引が古い順に1つずつ並んでいない")


def _check_years(series: pd.Series) -> list[int]:
    years = [int(y) for y in series.index]
    if not years or years != list(range(years[0], years[0] + len(years))):
        raise ValueError(f"{series.name}: 年が途切れなく古い順に並んでいない")
    return years


def _reindex_quarters(values: pd.Series, name: object) -> pd.Series:
    full = quarters(values.index[0], values.index[-1])
    return values.reindex(full).rename(name)
