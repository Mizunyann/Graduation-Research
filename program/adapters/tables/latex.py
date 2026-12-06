"""論文に入れる LaTeX の表を書く(README 3章 adapters/tables/)。

- booktabs の罫線を使った tabular だけを書く。table 環境や見出し(caption)は thesis/main.tex に書き、
  プログラムを回し直さずに見出しの文や置き場所を直せるようにする。
- 表の中身は application が決め、ここでは受け取った表を整えて書くだけにする。
- 表示のための丸めはここで行う。CSV は丸めずに書く。
- 依存パッケージを増やさないため、pandas の to_latex(jinja2 が要る)は使わない。
"""

from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
"""LaTeX で特別な意味を持つ記号と、その記号をそのまま表示する書き方。"""

ROW_GROUP_SEPARATOR = "："
"""row_groups の列で、区分と名前を分ける記号(「ほかの変数のラグ：実質GDP」など)。"""

_ROW_INDENT = r"\hspace*{1\zw}"
"""区分の見出しの行の下に並べる名前の字下げ。"""


def write_latex(
    table: pd.DataFrame,
    path: Path,
    decimals: Mapping[str, int | Sequence[int]],
    lower_bounds: Mapping[str, float] | None = None,
    groups: Mapping[str, tuple[str, str]] | None = None,
    widths: Mapping[str, str] | None = None,
    row_groups: str | None = None,
) -> None:
    """表を tabular として書く。索引は書かない。

    Args:
        table: 書く表。列名を見出しにする。
        path: 書き出すファイル。
        decimals: 小数の列の名前 → 小数の桁数。小数の列はすべて指定する(丸め方を黙って決めないため)。
            桁数の並び(行の数と同じ長さ)を渡すと、行ごとに桁数を変える(項目ごとに値を縦に並べる表に用いる)。
        lower_bounds: 列の名前 → 下限。下限より小さい値は「<下限」と書く(p 値の「<0.0001」など)。
        groups: 列の名前 → (上の段, 下の段)。指定すると見出しを2段にし、隣り合う列で上の段が同じものは
            1つにまとめて下に罫線を引く(2列以上をまとめたときだけ。1列だけのときは、長い名前を2段に折った見出しとして
            罫線を引かない)。指定しない列は、上の段を空け、下の段に列の名前を書く。
            列の名前が長く、縮めると読めない表に用いる(CSV の列の名前は変えない)。
        widths: 列の名前 → 列の幅(LaTeX の長さ。例："10\\zw")。指定した列は、その幅で左寄せにして折り返す。
            1つの列だけが長く、表が論文の幅に収まらないときに用いる。
        row_groups: 区分ごとにまとめる列の名前。その列の値が「区分：名前」(ROW_GROUP_SEPARATOR で分ける)の行は、
            区分が変わるところに区分だけの見出しの行を入れ、その下に名前だけを字下げして書く。区分のない値はそのまま書く。
            各行の頭に同じ区分が繰り返され、列が長くなりすぎる表に用いる(CSV の値は変えない)。

    欠けた値は空の欄にする(季節調整の結果の、当てはまらない欄など)。
    数値の列は右に、ほかの列は左に寄せる。
    """
    lower_bounds = lower_bounds or {}
    groups = groups or {}
    widths = widths or {}
    named = set(decimals) | set(lower_bounds) | set(groups) | set(widths) | ({row_groups} if row_groups else set())
    unknown = sorted(named - set(table.columns))
    if unknown:
        raise ValueError(f"桁数か下限か見出しの段か幅か区分を指定した列が表にない：{unknown}")
    aligns = [rf">{{\raggedright\arraybackslash}}p{{{widths[c]}}}" if c in widths else _align(table[c]) for c in table.columns]
    lines = [
        r"\begin{tabular}{" + "".join(aligns) + "}",
        r"\toprule",
        *_header(list(table.columns), groups),
        r"\midrule",
    ]
    # 行ごとに取り出すと整数が小数に変わるため、列ごとに整える
    for column, digits in decimals.items():
        if not isinstance(digits, Integral) and len(digits) != len(table):
            raise ValueError(f"{column}: 行ごとの桁数の数({len(digits)})が行の数({len(table)})と食い違う")
    cells = [
        [_cell(v, c, _row_decimals(decimals, i), lower_bounds) for i, v in enumerate(table[c].tolist())]
        for c in table.columns
    ]
    if row_groups is None:
        lines += [" & ".join(row) + r" \\" for row in zip(*cells)]
    else:
        lines += _grouped_rows(cells, list(table.columns).index(row_groups), table[row_groups].tolist())
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _grouped_rows(cells: list[list[str]], at: int, values: list[object]) -> list[str]:
    """row_groups の列の区分ごとに、区分だけの見出しの行を入れた表の行。"""
    lines, current = [], None
    for row, value in zip(zip(*cells), values):
        group, sep, name = str(value).partition(ROW_GROUP_SEPARATOR)
        if not sep:
            current = None
            lines.append(" & ".join(row) + r" \\")
            continue
        if group != current:
            # 区分の名前は右の空いた列にはみ出してよい(\multicolumn)。区分の列の幅を区分の名前で広げないため
            heading = [""] * at + [rf"\multicolumn{{{len(row) - at}}}{{l}}{{{escape(group)}}}"]
            lines.append(" & ".join(heading) + r" \\")
            current = group
        row = [_ROW_INDENT + escape(name) if k == at else c for k, c in enumerate(row)]
        lines.append(" & ".join(row) + r" \\")
    return lines


def _row_decimals(decimals: Mapping[str, int | Sequence[int]], row: int) -> dict[str, int]:
    """行 row での、列ごとの小数の桁数。"""
    return {c: d if isinstance(d, Integral) else int(d[row]) for c, d in decimals.items()}


def _header(columns: list[str], groups: Mapping[str, tuple[str, str]]) -> list[str]:
    """見出しの行。groups がなければ1段、あれば2段にする。"""
    if not groups:
        return [" & ".join(escape(str(c)) for c in columns) + r" \\"]
    top, rules = [], []
    start = 0
    while start < len(columns):
        label = groups[columns[start]][0] if columns[start] in groups else None
        end = start + 1
        while label is not None and end < len(columns) and groups.get(columns[end], (None,))[0] == label:
            end += 1
        if label is None:
            top.append("")
        else:
            top.append(rf"\multicolumn{{{end - start}}}{{c}}{{{escape(label)}}}")
            if end - start > 1:  # 1列だけなら、長い名前を2段に折った見出しなので線を引かない
                rules.append(rf"\cmidrule(lr){{{start + 1}-{end}}}")
        start = end
    bottom = [escape(groups[c][1]) if c in groups else escape(str(c)) for c in columns]
    lines = [" & ".join(top) + r" \\"]
    if rules:
        lines.append(" ".join(rules))
    return [*lines, " & ".join(bottom) + r" \\"]


def escape(text: str) -> str:
    """LaTeX で特別な意味を持つ記号を、そのまま表示される書き方に置き換える。"""
    return "".join(_ESCAPES.get(ch, ch) for ch in text)


def _align(column: pd.Series) -> str:
    numeric = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
    return "r" if numeric else "l"


def _cell(
    value: object, column: str, decimals: Mapping[str, int], lower_bounds: Mapping[str, float]
) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{column}: 真偽の値は、application で言葉にしてから渡す")
    if isinstance(value, Integral):
        return _signed(f"{value:d}")
    if isinstance(value, Real):
        if column not in decimals:
            raise ValueError(f"{column}: 小数の列の桁数が指定されていない")
        if column in lower_bounds and value < lower_bounds[column]:
            return "$<$" + _signed(f"{lower_bounds[column]:.{decimals[column]}f}")
        text = f"{value:.{decimals[column]}f}"
        if float(text) == 0:
            text = text.removeprefix("-")  # 丸めて0になった負の数を「-0.00」と書かない
        return _signed(text)
    return escape(str(value))


def _signed(text: str) -> str:
    """負の数の符号を、ハイフンではなく数式の負の記号にする。"""
    return f"$-${text[1:]}" if text.startswith("-") else text
