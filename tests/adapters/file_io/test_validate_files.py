"""results/validate/ の読み書き(adapters/file_io/validate.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from adapters.file_io import validate as io
from application.validate import (
    DIAGNOSTIC_COLUMNS,
    REJECTED_DIAGNOSTICS,
    REJECTED_SCORES,
    SCORE_COLUMNS,
    SCORES,
)
from core.hyperparams import Hyperparams
from core.period import quarter


def score_rows(origin="2012Q4", n=2):
    return pd.DataFrame(
        {
            "period_kind": "selection",
            "p": 1,
            "q_g": 0,
            "lam": 0.2,
            "theta": 0.25,
            "origin": origin,
            "horizon": range(1, n + 1),
            "variable": "gdp",
            "method": "bvar",
            "crps": 1 / 3,
            "error": -0.5,
            "covered": True,
            "fingerprint": "abc",
        }
    )[list(SCORE_COLUMNS)]


def test_append_and_read_back_without_rounding(tmp_path):
    assert io.read_table(tmp_path, SCORES).empty
    io.append_table(tmp_path, SCORES, score_rows("2012Q4"))
    io.append_table(tmp_path, SCORES, score_rows("2014Q4"))
    back = io.read_table(tmp_path, SCORES)
    assert len(back) == 4
    assert list(back["origin"]) == ["2012Q4"] * 2 + ["2014Q4"] * 2
    assert back["crps"].iloc[0] == 1 / 3
    assert back["covered"].dtype == bool
    assert (tmp_path / SCORES).read_text().count("period_kind") == 1  # 見出しは1回だけ


def test_append_rejects_wrong_columns_or_missing_values(tmp_path):
    with pytest.raises(ValueError, match="列"):
        io.append_table(tmp_path, SCORES, score_rows().drop(columns="crps"))
    rows = score_rows()
    rows.loc[0, "crps"] = float("nan")
    with pytest.raises(ValueError, match="欠けた値"):
        io.append_table(tmp_path, SCORES, rows)


def test_rewrite_replaces_rows(tmp_path):
    io.append_table(tmp_path, SCORES, score_rows(n=3))
    io.rewrite_table(tmp_path, SCORES, score_rows(n=1))
    assert len(io.read_table(tmp_path, SCORES)) == 1


def test_selected_round_trip(tmp_path):
    hp = Hyperparams(2, 4, 0.1, 0.5)
    io.write_selected(tmp_path, hp)
    assert io.read_selected(tmp_path) == hp


def test_read_selected_without_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="validate"):
        io.read_selected(tmp_path)


def test_fingerprint_changes_with_data_or_settings(tmp_path):
    csv = tmp_path / "model.csv"
    csv.write_text("quarter,gdp\n1994Q1,1.0\n")
    settings = {"chains": 4, "draws": 3000, "tune": 1000, "seed": 1}
    base = io.fingerprint(csv, settings)
    assert base == io.fingerprint(csv, dict(settings))
    assert base != io.fingerprint(csv, {**settings, "draws": 1000})
    csv.write_text("quarter,gdp\n1994Q1,1.5\n")
    assert base != io.fingerprint(csv, settings)


def test_clear_removes_only_validate_outputs(tmp_path):
    io.append_table(tmp_path, SCORES, score_rows())
    rejected = score_rows().assign(target_accept=0.8, tune=1000, draws=3000)
    io.append_table(tmp_path, REJECTED_SCORES, rejected[list(io.TABLE_COLUMNS[REJECTED_SCORES])])
    io.write_selected(tmp_path, Hyperparams(1, 0, 0.2, 0.25))
    io.write_paths(tmp_path, quarter("2021Q4"), xr.DataArray([[[1.0]]], dims=("draw", "period", "variable")))
    io.write_fit(tmp_path, quarter("2021Q4"), xr.Dataset({"coef": ("draw", [1.0, 2.0])}))
    io.write_csv(tmp_path, io.DRIVER_TABLES[0], pd.DataFrame({"origin": ["2021Q4"], "contribution": [1.0]}))
    seed_dir = io.seed_directory(tmp_path, 11)
    io.append_table(seed_dir, SCORES, score_rows())
    io.write_csv(tmp_path / io.SEEDS, io.SPREAD, pd.DataFrame({"seed": [1], "score": [1.0]}))
    io.write_check(tmp_path, {"redo": False})
    (tmp_path / "memo.txt").write_text("keep")
    io.clear(tmp_path)
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["memo.txt"]
    assert not seed_dir.exists()  # 種ごとのディレクトリも空になれば消す


def test_paths_and_fits_round_trip(tmp_path):
    origin = quarter("2022Q4")
    paths = xr.DataArray(
        np.arange(6.0).reshape(1, 2, 3),
        dims=("draw", "period", "variable"),
        coords={"period": ["2023Q1", "2023Q2"], "variable": ["a", "b", "c"]},
    )
    io.write_paths(tmp_path, origin, paths)
    xr.testing.assert_equal(io.read_paths(tmp_path, origin), paths.rename("paths"))
    with pytest.raises(FileNotFoundError, match="validate"):
        io.read_paths(tmp_path, quarter("2021Q4"))
    assert io.read_fit(tmp_path, origin) is None
    fit = xr.Dataset({"coef": ("draw", [1.0, 2.0])}, attrs={"max_lag": 2})
    io.write_fit(tmp_path, origin, fit)
    xr.testing.assert_identical(io.read_fit(tmp_path, origin), fit)


def test_seed_directory_and_check(tmp_path):
    assert io.seed_directory(tmp_path, 12) == tmp_path / "seeds" / "seed12"
    io.write_check(tmp_path, {"stage": "1段階目", "redo": True})
    text = (tmp_path / "seeds" / "check.json").read_text(encoding="utf-8")
    assert "1段階目" in text and text.endswith("\n")


def test_read_csv_and_check(tmp_path):
    table = pd.DataFrame({"stage": ["1段階目"], "score": [1 / 3]})
    io.write_csv(tmp_path, io.SELECTION, table)
    pd.testing.assert_frame_equal(io.read_csv(tmp_path, io.SELECTION), table)
    io.write_check(tmp_path, {"redo": False})
    assert io.read_check(tmp_path) == {"redo": False}
    with pytest.raises(FileNotFoundError, match="validate"):
        io.read_csv(tmp_path, io.TEST_SUMMARY)
    with pytest.raises(FileNotFoundError, match="seed-spread"):
        io.read_check(tmp_path / "none")


def test_diagnostic_columns_match_diagnostics_fields():
    from dataclasses import fields

    from application.ports import Diagnostics

    names = [f.name for f in fields(Diagnostics)]
    assert [c for c in DIAGNOSTIC_COLUMNS if c in names] == names


def test_rejected_diagnostics_have_same_columns_as_diagnostics():
    assert io.TABLE_COLUMNS[REJECTED_DIAGNOSTICS] == DIAGNOSTIC_COLUMNS
    assert {"target_accept", "tune", "draws"} <= set(DIAGNOSTIC_COLUMNS)
