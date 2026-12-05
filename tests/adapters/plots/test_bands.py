"""予測分布の図(adapters/plots/bands.py)のテスト。見た目は確かめず、ファイルができるかと、渡したものの食い違いを止めるかを確かめる。"""

import pandas as pd
import pytest

from adapters.plots.bands import _positions, plot_bands, plot_intervals
from application.report import Band, BandFigure, BandPanel, IntervalFigure, IntervalPanel

LABELS = ("2026Q1", "2026Q2", "2026Q3", "2026Q4")


def band(label, index=("2026Q3", "2026Q4"), inner=False):
    s = pd.Series([1.0, 2.0], index=list(index))
    return Band(label, s, s - 1, s + 1, (s - 0.5) if inner else None, (s + 0.5) if inner else None)


def test_writes_band_figure(tmp_path):
    actual = pd.Series([0.5, 0.8], index=["2026Q1", "2026Q2"])
    panels = (
        BandPanel("A と B", "%", LABELS, (band("A"), band("B", inner=True)), actual=actual, zero_line=True),
        BandPanel("B だけ", "兆円", LABELS, (band("B"),), tick_every=2),
    )
    path = tmp_path / "sub" / "fig.pdf"
    plot_bands(BandFigure("fig", panels, columns=2), path)
    assert path.read_bytes().startswith(b"%PDF")


def test_rejects_labels_outside_axis(tmp_path):
    panel = BandPanel("外れ", "%", LABELS, (band("A", index=("2027Q1", "2027Q2")),))
    with pytest.raises(ValueError, match="横軸にない"):
        plot_bands(BandFigure("fig", (panel,), columns=1), tmp_path / "fig.pdf")


def rows(labels):
    return pd.DataFrame(
        {"label": labels, "q05": -1.0, "q50": 0.0, "q95": 1.0, "group": ["元の仮定"] + ["感度分析"] * (len(labels) - 1)}
    )


def test_writes_interval_figure_and_checks_order(tmp_path):
    panels = (IntervalPanel("差", "%", rows(["元の仮定", "x", "y"])), IntervalPanel("差2", "兆円", rows(["元の仮定", "x", "y"])))
    path = tmp_path / "iv.pdf"
    plot_intervals(IntervalFigure("iv", panels, columns=2), path)
    assert path.read_bytes().startswith(b"%PDF")
    bad = (panels[0], IntervalPanel("差2", "兆円", rows(["元の仮定", "y", "x"])))
    with pytest.raises(ValueError, match="並びが違う"):
        plot_intervals(IntervalFigure("iv", bad, columns=2), tmp_path / "bad.pdf")


def test_positions_leave_gap_between_groups():
    assert _positions(["元の仮定", "感度分析", "感度分析", "付録"]).tolist() == [0.0, 1.6, 2.6, 4.2]
