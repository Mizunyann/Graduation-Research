"""results/ の CSV の書き出し(adapters/file_io/results.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from adapters.file_io.results import write_csv, write_table


def test_writes_without_rounding(tmp_path):
    table = pd.DataFrame({"mean": [1 / 3]}, index=["gdp"])
    path = tmp_path / "sub" / "summary.csv"
    write_csv(table, path, index_label="variable")
    back = pd.read_csv(path, index_col="variable")
    assert back.loc["gdp", "mean"] == 1 / 3


def test_rejects_missing_values(tmp_path):
    path = tmp_path / "summary.csv"
    with pytest.raises(ValueError, match="欠けた値"):
        write_csv(pd.DataFrame({"mean": [np.nan]}), path, index_label="variable")
    assert not path.exists()


def test_write_table_without_index(tmp_path):
    path = tmp_path / "sub" / "table.csv"
    write_table(pd.DataFrame({"期": ["2026Q3"], "中央値": [1 / 3]}), path)
    back = pd.read_csv(path)
    assert list(back.columns) == ["期", "中央値"] and back.loc[0, "中央値"] == 1 / 3
    with pytest.raises(ValueError, match="欠けた値"):
        write_table(pd.DataFrame({"中央値": [np.nan]}), tmp_path / "other.csv")
