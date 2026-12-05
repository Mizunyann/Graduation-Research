"""モデルに入れる形にする部品(adapters/transforms/model_form.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from adapters.transforms.model_form import dummy_series, log100
from core.dummies import DUMMIES
from core.period import quarters
from core.timeline import FORECAST, FULL_SAMPLE


def test_log100():
    series = pd.Series([1.0, np.e], name="x")
    assert log100(series).tolist() == pytest.approx([0.0, 100.0])


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan])
def test_log100_rejects_nonpositive_or_missing(value):
    with pytest.raises(ValueError):
        log100(pd.Series([1.0, value]))


def test_each_dummy_is_one_only_in_its_quarter():
    for dummy in DUMMIES:
        series = dummy_series(dummy, FULL_SAMPLE)
        assert series.name == dummy.spec.name
        assert series.sum() == 1
        assert series[dummy.quarter] == 1


def test_dummies_are_zero_in_forecast_period():
    assert all(dummy_series(d, FORECAST).sum() == 0 for d in DUMMIES)


def test_dummy_rejects_non_quarterly_index():
    with pytest.raises(ValueError):
        dummy_series(DUMMIES[0], quarters("2020Q1", "2020Q2").asfreq("M"))
