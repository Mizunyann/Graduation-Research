"""変数ごとの時系列の図(README 3章 results/describe/)。

1枚の中に、1変数1枠で3列に並べる。枠ごとに縦軸を持ち、縦軸の名前は変数の単位とする。
背景に色を付ける期間は application から受け取り、ここでは決めない。
"""

import math
import textwrap
from collections.abc import Sequence
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

import adapters.plots  # noqa: F401  日本語のフォントの設定
from application.describe import Span
from core.variable_spec import VariableSpec

COLUMNS = 3
"""1行に並べる枠の数。"""

WIDTH_INCH = 16 / 2.54
"""図の幅(A4 の本文の幅の約16cm)。"""

ROW_HEIGHT_INCH = 2.1
"""枠の1行あたりの高さ。"""

LEGEND_HEIGHT_INCH = 0.35
"""図の下の、期間の凡例に空ける高さ。"""

TITLE_CHARS = 16
"""枠の題(変数の名前)の1行の文字数の上限。長い名前が隣の枠や図の外にはみ出さないようにする。"""

BREAK_AFTER = "の、で"
"""名前を折り返すときに、その後で切ってよい文字(助詞と読点)。"""

UNIT_FONT_SIZE = 7
"""縦軸の名前(単位)の文字の大きさ(ポイント)。"""

UNIT_CHARS = 12
"""縦軸の名前(単位)の1行に、UNIT_FONT_SIZE のまま収める文字数。単位は括弧の前でだけ改行し、
それでも長い行があれば、括弧の中で改行せずに済むよう文字を小さくする。"""

YEAR_STEP = 10
"""横軸の目盛りの間隔(年)。"""

LINE_COLOR = "#1f4e79"
"""系列の線の色。1枠に1本だけなので、色で見分ける必要はない。"""

SPAN_COLORS = ("#d6e4f0", "#f6dcc0")
"""期間の背景の色(並べた順)。系列の線より目立たないよう薄くする。2色の差は小さいため、
期間の境目は下の縦線でも示す。"""

BOUNDARY_COLOR = "#666666"
"""2つ目以降の期間の始まりに引く縦線の色。色だけに頼らず、位置でも期間の境目を示す。"""


def plot_panels(
    levels: pd.DataFrame, specs: Sequence[VariableSpec], spans: Sequence[Span], path: Path
) -> None:
    """specs の順に1変数1枠の時系列の図を書き、PDF で保存する。"""
    if not specs:
        raise ValueError("図に描く変数がない")
    if len(spans) > len(SPAN_COLORS):
        raise ValueError(f"背景に示す期間は{len(SPAN_COLORS)}つまで")
    missing = [spec.name for spec in specs if spec.name not in levels.columns]
    if missing:
        raise ValueError(f"図に描く変数の列がない：{missing}")

    columns = min(COLUMNS, len(specs))
    rows = math.ceil(len(specs) / columns)
    legend = LEGEND_HEIGHT_INCH if spans else 0.0
    height = ROW_HEIGHT_INCH * rows + legend
    fig, axes = plt.subplots(rows, columns, figsize=(WIDTH_INCH, height), squeeze=False)
    x = levels.index.to_timestamp(how="start")
    for ax, spec in zip(axes.flat, specs):
        for k, (span, color) in enumerate(zip(spans, SPAN_COLORS)):
            ax.axvspan(span.start.start_time, span.end.end_time, color=color, linewidth=0)
            if k > 0:
                ax.axvline(span.start.start_time, color=BOUNDARY_COLOR, linewidth=0.6)
        ax.plot(x, levels[spec.name].to_numpy(), color=LINE_COLOR, linewidth=1.0)
        ax.set_title(_title(spec), fontsize=9)
        unit_lines = _split_paren(spec.unit)
        longest = max(len(line) for line in unit_lines)
        ax.set_ylabel(
            "\n".join(unit_lines), fontsize=UNIT_FONT_SIZE * min(1.0, UNIT_CHARS / longest)
        )
        ax.xaxis.set_major_locator(mdates.YearLocator(YEAR_STEP))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(specs) :]:
        ax.set_visible(False)
    if spans:
        handles = [Patch(color=c, label=s.label) for s, c in zip(spans, SPAN_COLORS)]
        fig.legend(handles=handles, loc="lower center", ncol=len(spans), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, legend / height, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _title(spec: VariableSpec) -> str:
    """枠の題。宣言に plot_label があればそれを使い、なければ label を規則で折り返す。"""
    return spec.plot_label if spec.plot_label is not None else _wrap(spec.label, TITLE_CHARS)


def _wrap(text: str, width: int) -> str:
    """長い名前を2行に折り返す。変数ごとの書き込みなしで、なるべく意味の切れ目で切る。

    1. 括弧の補足があれば、その前で切る(括弧の中は切らない)。
    2. なければ、BREAK_AFTER の文字のうち、真ん中に最も近いものの後で切る。
    3. それでも width を超える行は、文字数で折り返す。
    """
    if len(text) <= width:
        return text
    head, paren, rest = text.partition("(")
    if paren and head:
        parts = [head, paren + rest]
    else:
        cuts = [i + 1 for i, ch in enumerate(text[:-1]) if ch in BREAK_AFTER]
        if cuts:
            cut = min(cuts, key=lambda i: abs(i - len(text) / 2))
            parts = [text[:cut], text[cut:]]
        else:
            parts = [text]
    return "\n".join(textwrap.fill(part, width) for part in parts)


def _split_paren(text: str) -> list[str]:
    """括弧の補足があり、全体が長ければ、括弧の前で2行に分ける。括弧の中では分けない。"""
    head, paren, rest = text.partition("(")
    if len(text) <= UNIT_CHARS or not (paren and head):
        return [text]
    return [head, paren + rest]
