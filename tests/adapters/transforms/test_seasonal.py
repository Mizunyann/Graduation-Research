"""季節調整(adapters/transforms/seasonal.py)のテスト。

x13as を実際に呼び、季節の動きと外れ値を入れた合成データで確かめる。
"""

import numpy as np
import pandas as pd
import pytest

from adapters.transforms.seasonal import (
    X13OutputError,
    parse_arima_model,
    parse_log_transform,
    parse_outliers,
    parse_qs_pvalue,
    x13,
)
from core.timeline import FULL_SAMPLE


def synthetic(seasonal_amplitude: float) -> pd.Series:
    rng = np.random.default_rng(0)
    n = len(FULL_SAMPLE)
    log_level = np.cumsum(rng.normal(0.005, 0.01, n))
    log_level += seasonal_amplitude * np.resize([1.0, -1.0, 0.5, -0.5], n)
    log_level[FULL_SAMPLE.get_loc(pd.Period("2008Q4", freq="Q-DEC")) :] -= 0.15  # 水準の変化
    log_level[FULL_SAMPLE.get_loc(pd.Period("2011Q1", freq="Q-DEC"))] += 0.1  # 1期だけの外れ値
    return pd.Series(100 * np.exp(log_level), index=FULL_SAMPLE, name="x")


@pytest.fixture(scope="module")
def seasonal_result():
    return x13(synthetic(0.02))


def test_adjusted_series_keeps_the_index(seasonal_result):
    assert seasonal_result.adjusted.index.equals(FULL_SAMPLE)
    assert seasonal_result.adjusted.name == "x"


def test_seasonality_is_detected_and_removed(seasonal_result):
    assert seasonal_result.qs_pvalue < 0.05
    # 季節調整済みの系列には、同じ四半期どうしの偏りが残らない
    diff = np.log(seasonal_result.adjusted).diff()
    by_quarter = diff.groupby(FULL_SAMPLE.quarter).mean()
    assert by_quarter.max() - by_quarter.min() < 0.01


def test_automatic_choices_are_read(seasonal_result):
    assert seasonal_result.log_transform is True
    assert seasonal_result.arima_model.startswith("(")
    assert set(seasonal_result.outliers) >= {"LS2008.4", "AO2011.1"}


def test_no_seasonality_gives_large_pvalue():
    assert x13(synthetic(0.0)).qs_pvalue >= 0.05


def test_missing_values_are_rejected():
    series = synthetic(0.02)
    series.iloc[3] = np.nan
    with pytest.raises(ValueError):
        x13(series)


OUTPUT = """
 *****   AICC (with aicdiff=-2.00) prefers log transformation   *****
  Automatically Identified Outliers
    LS2008.4                    -0.1577         0.00948       -16.63
    AO2011.1                     0.1151         0.00647        17.79

 ARIMA Model:  (0 1 1)(0 1 1)
  QS statistic for seasonality:
  Original Series                                   221.06  (P-Value =     0.0123)
  Original Series (EV adj)                          221.06  (P-Value =     0.0000)

  QS statistic for seasonality (starting 2002.3):
  Original Series                                   162.25  (P-Value =     0.5000)
"""


def test_parsers_read_the_full_series_original_qs():
    assert parse_qs_pvalue(OUTPUT) == 0.0123
    assert parse_arima_model(OUTPUT) == "(0 1 1)(0 1 1)"
    assert parse_log_transform(OUTPUT) is True
    assert parse_outliers(OUTPUT) == ("LS2008.4", "AO2011.1")


def test_parsers_reject_unexpected_output():
    with pytest.raises(X13OutputError):
        parse_qs_pvalue("")
    with pytest.raises(X13OutputError):
        parse_log_transform("")
    assert parse_outliers("") == ()
