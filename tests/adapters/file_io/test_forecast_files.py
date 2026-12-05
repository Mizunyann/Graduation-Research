"""results/forecast/ の読み書き(adapters/file_io/forecast.py)のテスト。"""

import hashlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from adapters.file_io import forecast as io


def test_fit_round_trip_and_hash(tmp_path):
    ds = xr.Dataset({"coef": (("draw", "column"), np.arange(6.0).reshape(2, 3))}, attrs={"future_seed": 5})
    digest = io.write_fit(tmp_path, ds)
    assert digest == hashlib.sha256((tmp_path / io.FIT).read_bytes()).hexdigest()
    loaded, again = io.read_fit(tmp_path)
    xr.testing.assert_identical(loaded, ds)
    assert again == digest


def test_summary_allows_missing_only_in_p_positive(tmp_path):
    table = pd.DataFrame({"indicator": ["debt", "debt"], "scenario": ["A", "B-A"], "mean": [1.0, 0.5],
                          "p_positive": [np.nan, 0.9]})
    io.write_summary(tmp_path, table)
    assert pd.read_csv(tmp_path / io.SUMMARY)["p_positive"].isna().tolist() == [True, False]
    with pytest.raises(ValueError, match="欠けた値"):
        io.write_summary(tmp_path, table.assign(mean=[np.nan, 0.5]))
    with pytest.raises(ValueError, match="欠けた値"):
        io.write_bounds(tmp_path, pd.DataFrame({"scenario": ["A"], "boj_share_at_bound": [np.nan]}))


def test_meta_and_missing_files(tmp_path):
    io.write_meta(tmp_path, {"fit_sha256": "abc", "diagnostics": {"max_rhat": 1.001}})
    assert io.read_meta(tmp_path)["fit_sha256"] == "abc"
    with pytest.raises(ValueError):
        io.write_meta(tmp_path, {"x": float("nan")})
    with pytest.raises(FileNotFoundError, match="forecast 段階"):
        io.read_fit(tmp_path / "none")


def test_read_summary_bounds_and_paths(tmp_path):
    summary = pd.DataFrame(
        {"indicator": ["debt", "interest_fy"], "scenario": ["B-A", "A"], "period": ["2026Q3", "2027"],
         "q50": [1 / 3, 2.0], "p_positive": [0.5, np.nan]}
    )
    io.write_summary(tmp_path, summary)
    back = io.read_summary(tmp_path)
    assert back["period"].tolist() == ["2026Q3", "2027"]  # 年度も文字列のまま
    assert back.loc[0, "q50"] == 1 / 3
    bounds = pd.DataFrame({"scenario": ["A"], "period": ["2026Q3"], "boj_share_at_bound": [0.25]})
    io.write_bounds(tmp_path, bounds)
    pd.testing.assert_frame_equal(io.read_bounds(tmp_path), bounds)
    paths = xr.Dataset({"level": (("draw", "period"), np.ones((2, 1)))}, coords={"period": ["2026Q3"]})
    io.write_paths(tmp_path, paths)
    xr.testing.assert_identical(io.read_paths(tmp_path), paths)
    with pytest.raises(FileNotFoundError, match="sensitivity"):
        io.read_summary(tmp_path / "none")


def test_driver_table_round_trip_allows_missing_per_yen(tmp_path):
    table = pd.DataFrame(
        {"factor": ["constant", "treatment:g"], "contribution": [0.0, 5.8], "yen": [0.0, 83.0],
         "addon_total": [np.nan, 25.6], "per_yen": [np.nan, 3.2]}
    )
    io.write_driver_table(tmp_path, "drivers", table)
    pd.testing.assert_frame_equal(io.read_driver_table(tmp_path, "drivers"), table)
    with pytest.raises(ValueError, match="欠けた値"):
        io.write_driver_table(tmp_path, "refit", pd.DataFrame({"case": ["full"], "coefficient": [np.nan]}))
    with pytest.raises(FileNotFoundError):
        io.read_driver_table(tmp_path, "none")
