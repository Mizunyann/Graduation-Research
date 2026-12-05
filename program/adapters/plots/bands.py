"""予測分布の図(README 3章 adapters/plots/)。

- 帯の図(plot_bands)：枠ごとに、系列の中央値の線と区間の帯(90%、あれば50%)を描き、実績を重ねる。
- 点と横棒の図(plot_intervals)：場合ごとに、中央値の点と90%区間の横棒を縦に並べる。
何を描くか(指標・期・場合)は application の report.py が決め、ここでは受け取ったものを描くだけにする。
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import adapters.plots  # noqa: F401  日本語のフォントの設定
from adapters.plots.timeseries import WIDTH_INCH
from application.report import BandFigure, BandPanel, IntervalFigure

ROW_HEIGHT_INCH = 2.2
"""帯の図の、枠の1行あたりの高さ。"""

LEGEND_HEIGHT_INCH = 0.35
"""図の下の凡例に空ける高さ。"""

BAND_COLORS = ("#1f4e79", "#c55a11", "#548235", "#7030a0", "#bf9000")
"""系列の色(並べた順)。シナリオA・Bは最初の2色。validate の図の5つの起点まで見分けられる数にする。"""

ACTUAL_COLOR = "#000000"
"""実績の線の色。"""

OUTER_ALPHA, INNER_ALPHA = 0.18, 0.32
"""90%区間・50%区間の帯の濃さ。重なっても中央値の線が見えるよう薄くする。"""

ACTUAL_LABEL = "実績"

INTERVAL_ROW_INCH = 0.17
"""点と横棒の図の、場合1つあたりの高さ。"""

GROUP_GAP = 0.6
"""点と横棒の図で、まとまり(元の仮定・感度分析・付録)の境目に空ける間(行の高さを1とする)。"""


def plot_bands(figure: BandFigure, path: Path) -> None:
    """帯の図を書き、PDF で保存する。"""
    if not figure.panels:
        raise ValueError(f"{figure.name}: 描く枠がない")
    columns = min(figure.columns, len(figure.panels))
    rows = math.ceil(len(figure.panels) / columns)
    row_height = figure.row_height if figure.row_height is not None else ROW_HEIGHT_INCH
    height = row_height * rows + LEGEND_HEIGHT_INCH
    fig, axes = plt.subplots(rows, columns, figsize=(WIDTH_INCH, height), squeeze=False)
    small = columns > 2 or row_height < ROW_HEIGHT_INCH  # 枠が小さい図は文字を小さくする
    # 色は系列の名前で決める。枠によって系列の数が違っても(シナリオBだけの枠など)、同じ名前は同じ色にする
    names = list(dict.fromkeys(band.label for panel in figure.panels for band in panel.bands))
    if len(names) > len(BAND_COLORS):
        raise ValueError(f"{figure.name}: 系列は{len(BAND_COLORS)}つまで")
    colors = dict(zip(names, BAND_COLORS))
    handles: dict[str, object] = {}
    for ax, panel in zip(axes.flat, figure.panels):
        _draw_panel(ax, panel, colors, handles, small)
    for ax in axes.flat[len(figure.panels) :]:
        ax.set_visible(False)
    fig.legend(
        handles=list(handles.values()),
        labels=list(handles),
        loc="lower center",
        ncol=min(len(handles), 6),
        fontsize=7,
        frameon=False,
    )
    fig.tight_layout(rect=(0, LEGEND_HEIGHT_INCH / height, 1, 1))
    _save(fig, path)


def _draw_panel(ax, panel: BandPanel, colors: dict[str, str], handles: dict, small: bool) -> None:
    position = {label: k for k, label in enumerate(panel.labels)}

    def xs(index) -> np.ndarray:
        missing = [label for label in index if label not in position]
        if missing:
            raise ValueError(f"{panel.title}: 横軸にない目盛りがある：{missing[:3]}")
        return np.array([position[label] for label in index])

    if panel.zero_line:
        ax.axhline(0, color="#666666", linewidth=0.6)
    for band in panel.bands:
        color = colors[band.label]
        x = xs(band.median.index)
        if band.lower is not None and band.upper is not None:
            ax.fill_between(x, band.lower.to_numpy(), band.upper.to_numpy(), color=color, alpha=OUTER_ALPHA, lw=0)
        if band.inner_lower is not None and band.inner_upper is not None:
            ax.fill_between(
                x, band.inner_lower.to_numpy(), band.inner_upper.to_numpy(), color=color, alpha=INNER_ALPHA, lw=0
            )
        ax.plot(x, band.median.to_numpy(), color=color, linewidth=1.0)
        handles.setdefault(band.label, Line2D([], [], color=color, linewidth=1.0))
    if panel.actual is not None:
        ax.plot(xs(panel.actual.index), panel.actual.to_numpy(), color=ACTUAL_COLOR, linewidth=0.9)
        handles.setdefault(ACTUAL_LABEL, Line2D([], [], color=ACTUAL_COLOR, linewidth=0.9))
    if any(b.lower is not None for b in panel.bands):
        handles.setdefault("90%区間", Patch(color="#888888", alpha=OUTER_ALPHA * 2))
    if any(b.inner_lower is not None for b in panel.bands):
        handles.setdefault("50%区間", Patch(color="#888888", alpha=INNER_ALPHA * 2))

    ticks = list(range(0, len(panel.labels), panel.tick_every))
    ax.set_xticks(ticks, [panel.labels[k] for k in ticks], rotation=90 if len(ticks) > 6 else 0)
    ax.set_xlim(-0.5, len(panel.labels) - 0.5)
    size = 6 if small else 7
    ax.tick_params(labelsize=size - 1 if small else size)
    ax.set_title(panel.title, fontsize=size + 1)
    ax.set_ylabel(panel.unit, fontsize=size)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_intervals(figure: IntervalFigure, path: Path) -> None:
    """点と横棒の図を書き、PDF で保存する。どの枠も同じ場合を同じ順に並べ、場合の名前は左の列にだけ書く。"""
    if not figure.panels:
        raise ValueError(f"{figure.name}: 描く枠がない")
    first = figure.panels[0].rows
    for panel in figure.panels[1:]:
        if list(panel.rows["label"]) != list(first["label"]):
            raise ValueError(f"{figure.name}: 枠によって場合の並びが違う")
    y = _positions(list(first["group"]))
    columns = min(figure.columns, len(figure.panels))
    n_rows = math.ceil(len(figure.panels) / columns)
    panel_height = INTERVAL_ROW_INCH * (y.max() + 2) + 0.6
    fig, axes = plt.subplots(
        n_rows, columns, figsize=(WIDTH_INCH, panel_height * n_rows), squeeze=False, sharey=True
    )
    groups = list(dict.fromkeys(first["group"]))
    color_of = {g: BAND_COLORS[k % len(BAND_COLORS)] for k, g in enumerate(groups)}
    for ax, panel in zip(axes.flat, figure.panels):
        rows = panel.rows
        colors = [color_of[g] for g in rows["group"]]
        ax.axvline(0, color="#666666", linewidth=0.6)
        ax.hlines(y, rows["q05"], rows["q95"], colors=colors, linewidth=1.2)
        ax.scatter(rows["q50"], y, color=colors, s=8, zorder=3)
        ax.set_title(panel.title, fontsize=7)
        ax.set_xlabel(panel.unit, fontsize=6)
        ax.tick_params(labelsize=6)
        ax.grid(axis="x", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_yticks(y, list(first["label"]))
    axes[0, 0].invert_yaxis()
    for ax in axes.flat[len(figure.panels) :]:
        ax.set_visible(False)
    fig.tight_layout()
    _save(fig, path)


def _positions(groups: list[str]) -> np.ndarray:
    """場合ごとの縦の位置。まとまりが変わるところで GROUP_GAP だけ間を空ける。"""
    out, y = [], 0.0
    for k, group in enumerate(groups):
        if k > 0 and group != groups[k - 1]:
            y += GROUP_GAP
        out.append(y)
        y += 1
    return np.array(out)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
