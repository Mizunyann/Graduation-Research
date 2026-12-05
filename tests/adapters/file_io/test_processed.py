"""data/processed/ の読み書き(adapters/file_io/processed.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from adapters.file_io.processed import (
    read_excluded,
    read_levels,
    read_model,
    read_seasonal,
    write_processed,
)
from application.preprocess import EXCLUDED_COLUMNS, SEASONAL_COLUMNS, Processed
from core.timeline import FULL_SAMPLE


@pytest.fixture
def processed():
    levels = pd.DataFrame({"gdp": np.linspace(100.0, 130.0, len(FULL_SAMPLE)) / 3}, index=FULL_SAMPLE)
    model = levels.assign(gdp=100 * np.log(levels["gdp"]), d=0)
    seasonal = pd.DataFrame(
        [["自分でかける", 0.0123, True, "(0 1 1)(0 1 1)", True, "LS2008.4 AO2011.1"]],
        index=["gdp"],
        columns=list(SEASONAL_COLUMNS),
    )
    excluded = pd.DataFrame(
        [["foreign", "タイ", FULL_SAMPLE[1], 1 / 3], ["foreign", "ベトナム", FULL_SAMPLE[1], 0.0021]],
        columns=list(EXCLUDED_COLUMNS),
    )
    return Processed(levels=levels, model=model, seasonal=seasonal, excluded=excluded)


def test_round_trip_keeps_values_exactly(tmp_path, processed):
    write_processed(processed, tmp_path)
    pd.testing.assert_frame_equal(read_levels(tmp_path), processed.levels)
    pd.testing.assert_frame_equal(read_model(tmp_path), processed.model)
    pd.testing.assert_frame_equal(read_seasonal(tmp_path), processed.seasonal)
    pd.testing.assert_frame_equal(read_excluded(tmp_path), processed.excluded)
    assert (tmp_path / "excluded_components.csv").read_text(encoding="utf-8").splitlines()[1].startswith(
        "foreign,タイ,1994Q2,"
    )


def test_quarter_is_written_like_1994Q1(tmp_path, processed):
    write_processed(processed, tmp_path)
    assert (tmp_path / "levels.csv").read_text().splitlines()[1].startswith("1994Q1,")


def test_missing_values_stop_before_writing(tmp_path, processed):
    processed.levels.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        write_processed(processed, tmp_path)
    assert not list(tmp_path.iterdir())


def test_missing_weight_stops_before_writing(tmp_path, processed):
    processed.excluded.loc[0, "weight"] = np.nan
    with pytest.raises(ValueError, match="excluded_components"):
        write_processed(processed, tmp_path)


def test_reading_before_preprocess_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_levels(tmp_path)
