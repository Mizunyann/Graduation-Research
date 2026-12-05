"""data/scenarios/ の読み書き(adapters/file_io/scenarios.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from core.timeline import FORECAST

from adapters.file_io import scenarios as io


def test_round_trip(tmp_path):
    record = {"e0": 0.9, "e1": 0.5, "coefficients": {"e0": {"coef": 0.9, "se": 0.1}}}
    io.write_tax_elasticity(tmp_path / "scenarios", record)
    assert io.read_tax_elasticity(tmp_path / "scenarios") == record


def test_rejects_nan_and_missing_file(tmp_path):
    with pytest.raises(ValueError, match="欠けた値"):
        io.write_tax_elasticity(tmp_path, {"coefficients": {"e0": {"se": float("nan")}}})
    assert not (tmp_path / io.TAX_ELASTICITY).exists()
    with pytest.raises(FileNotFoundError, match="scenarios 段階"):
        io.read_tax_elasticity(tmp_path)


def test_round_trip_of_scenario_inputs(tmp_path):
    exogenous = pd.DataFrame({"oil": np.linspace(70.0, 80.0, len(FORECAST)), "ust10y": 4.5}, index=FORECAST)
    io.write_exogenous(tmp_path, exogenous)
    pd.testing.assert_frame_equal(io.read_exogenous(tmp_path), exogenous)

    index = pd.MultiIndex.from_product([FORECAST[:2], ["spend", "invest"]], names=["quarter", "variable"])
    treatment = pd.DataFrame({"extension": [1.0, 7.0, 1.1, 7.1], "addon": [0.0, 0.0, 1.28, 0.48]}, index=index)
    io.write_treatment(tmp_path, treatment)
    pd.testing.assert_frame_equal(io.read_treatment(tmp_path), treatment)

    annual = pd.DataFrame(
        {"spend": [5.13, 5.13], "invest": [1.94, 1.35]}, index=pd.Index([2030, 2031], name="fiscal_year")
    )
    io.write_addon_annual(tmp_path, annual)
    pd.testing.assert_frame_equal(io.read_addon_annual(tmp_path), annual)


def test_scenario_inputs_reject_nan_wrong_columns_and_missing_file(tmp_path):
    with pytest.raises(ValueError, match="欠けた値"):
        io.write_exogenous(tmp_path, pd.DataFrame({"oil": [np.nan]}, index=FORECAST[:1]))
    assert not (tmp_path / io.EXOGENOUS).exists()
    index = pd.MultiIndex.from_product([FORECAST[:1], ["spend"]], names=["quarter", "variable"])
    with pytest.raises(ValueError, match="列"):
        io.write_treatment(tmp_path, pd.DataFrame({"total": [1.0]}, index=index))
    for read in (io.read_exogenous, io.read_treatment, io.read_addon_annual):
        with pytest.raises(FileNotFoundError, match="scenarios 段階"):
            read(tmp_path)
