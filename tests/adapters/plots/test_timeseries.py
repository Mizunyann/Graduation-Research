"""時系列の図(adapters/plots/timeseries.py)のテスト。見た目は確かめず、ファイルができるかだけを確かめる。"""

import numpy as np
import pandas as pd
import pytest

from adapters.plots.timeseries import _title, _wrap, plot_panels
from application.describe import SPANS
from core.timeline import FULL_SAMPLE
from core.variable_spec import Form, Role, Seasonal, VariableSpec


def spec(name):
    label = "とても長い名前の変数(括弧の中の補足がある)"
    return VariableSpec(name, label, Role.ENDOGENOUS, Form.LEVEL, Seasonal.NONE, "兆円(2020暦年連鎖価格)")


@pytest.mark.parametrize("count", [1, 3, 4])
def test_writes_pdf(tmp_path, count):
    specs = [spec(f"v{i}") for i in range(count)]
    levels = pd.DataFrame(
        {s.name: np.linspace(1.0, 2.0, len(FULL_SAMPLE)) for s in specs}, index=FULL_SAMPLE
    )
    path = tmp_path / "sub" / "fig.pdf"
    plot_panels(levels, specs, SPANS, path)
    assert path.read_bytes().startswith(b"%PDF")


def test_rejects_missing_column(tmp_path):
    levels = pd.DataFrame({"v0": np.ones(len(FULL_SAMPLE))}, index=FULL_SAMPLE)
    with pytest.raises(ValueError, match="列がない"):
        plot_panels(levels, [spec("v1")], SPANS, tmp_path / "fig.pdf")


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("短い名前", "短い名前"),
        ("消費者物価指数(生鮮食品を除く総合)", "消費者物価指数\n(生鮮食品を除く総合)"),
        ("戦略分野に対応する業種の民間企業設備投資額", "戦略分野に対応する業種の\n民間企業設備投資額"),
        ("あいうえおかきくけこさしすせそたちつ", "あいうえおかきくけこさしすせそた\nちつ"),
    ],
)
def test_wrap_prefers_parenthesis_then_particle(label, expected):
    assert _wrap(label, 16) == expected


def test_plot_label_overrides_rule():
    label = "輸出ウエイトで加重した海外の実質GDP"
    plot_label = "輸出ウエイトで加重した\n海外の実質GDP"
    declared = VariableSpec(
        "x", label, Role.EXOGENOUS, Form.LOG100, Seasonal.NONE, "", plot_label=plot_label
    )
    assert _title(declared) == plot_label
    assert _title(spec("y")) == _wrap(spec("y").label, 16)
