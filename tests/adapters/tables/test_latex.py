"""LaTeX の表の書き出し(adapters/tables/latex.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest

from adapters.tables.latex import escape, write_latex


def read(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_writes_booktabs_tabular(tmp_path):
    table = pd.DataFrame({"変数": ["GDP", "金利"], "平均": [134.1329, -0.004], "観測数": [130, 130]})
    path = tmp_path / "sub" / "t.tex"
    write_latex(table, path, {"平均": 2})
    assert read(path) == [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"変数 & 平均 & 観測数 \\",
        r"\midrule",
        r"GDP & 134.13 & 130 \\",
        r"金利 & 0.00 & 130 \\",  # 丸めて0になった負の数に符号を付けない
        r"\bottomrule",
        r"\end{tabular}",
    ]


def test_negative_numbers_use_math_minus(tmp_path):
    path = tmp_path / "t.tex"
    write_latex(pd.DataFrame({"x": [-1.234], "n": [-3]}), path, {"x": 1})
    assert read(path)[4] == r"$-$1.2 & $-$3 \\"


def test_missing_values_become_empty_cells(tmp_path):
    table = pd.DataFrame({"名前": ["a", "b"], "p": [0.01234, np.nan], "型": ["(0 1 1)", np.nan]})
    path = tmp_path / "t.tex"
    write_latex(table, path, {"p": 3})
    assert read(path)[4:6] == [r"a & 0.012 & (0 1 1) \\", r"b &  &  \\"]


def test_escapes_special_characters():
    assert escape("3%→5% & a_b #1 $x$ {y} ~^\\") == (
        r"3\%→5\% \& a\_b \#1 \$x\$ \{y\} \textasciitilde{}\textasciicircum{}\textbackslash{}"
    )


def test_float_column_without_decimals_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="桁数が指定されていない"):
        write_latex(pd.DataFrame({"x": [1.5]}), tmp_path / "t.tex", {})


def test_decimals_for_unknown_column_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="表にない"):
        write_latex(pd.DataFrame({"x": [1.5]}), tmp_path / "t.tex", {"x": 1, "y": 2})


def test_bool_values_are_rejected(tmp_path):
    with pytest.raises(TypeError, match="真偽"):
        write_latex(pd.DataFrame({"x": [True]}), tmp_path / "t.tex", {})


def test_values_below_lower_bound(tmp_path):
    path = tmp_path / "t.tex"
    write_latex(pd.DataFrame({"p": [0.0, 0.0088, np.nan]}), path, {"p": 4}, {"p": 1e-4})
    assert read(path)[4:7] == [r"$<$0.0001 \\", r"0.0088 \\", r" \\"]


def test_lower_bound_for_unknown_column_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="表にない"):
        write_latex(pd.DataFrame({"x": [1.5]}), tmp_path / "t.tex", {"x": 1}, {"y": 0.1})


def test_groups_make_two_header_rows(tmp_path):
    """上の段が同じ隣り合う列は1つにまとめ、指定しない列は上の段を空ける。罫線は2列以上をまとめたときだけ引く。"""
    table = pd.DataFrame({"年度": ["2027年度"], "x A": [1.0], "x B": [2.0], "y A": [3.0]})
    groups = {"x A": ("x", "A"), "x B": ("x", "B"), "y A": ("y", "A")}
    path = tmp_path / "t.tex"
    write_latex(table, path, {"x A": 1, "x B": 1, "y A": 1}, groups=groups)
    assert read(path)[:6] == [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{x} & \multicolumn{1}{c}{y} \\",
        r"\cmidrule(lr){2-3}",
        r"年度 & A & B & A \\",
        r"\midrule",
    ]


def test_groups_must_name_existing_columns(tmp_path):
    with pytest.raises(ValueError, match="表にない"):
        write_latex(pd.DataFrame({"x": [1.5]}), tmp_path / "t.tex", {"x": 1}, groups={"y": ("a", "b")})


def test_row_decimals_change_digits_by_row(tmp_path):
    """桁数の並びを渡すと、行ごとに桁数を変える(項目を縦に並べる表)。"""
    table = pd.DataFrame({"項目": ["e", "観測数", "相関"], "値": [2.01544, 30.0, -0.4291]})
    path = tmp_path / "t.tex"
    write_latex(table, path, {"値": [4, 0, 3]})
    assert read(path)[4:7] == [r"e & 2.0154 \\", r"観測数 & 30 \\", r"相関 & $-$0.429 \\"]


def test_row_decimals_must_match_rows(tmp_path):
    with pytest.raises(ValueError, match="行の数"):
        write_latex(pd.DataFrame({"x": [1.5, 2.5]}), tmp_path / "t.tex", {"x": [1]})


def test_widths_make_wrapped_columns(tmp_path):
    """幅を指定した列は、左寄せで折り返す p 列になる。"""
    path = tmp_path / "t.tex"
    write_latex(pd.DataFrame({"名前": ["長い名前"], "x": [1.5]}), path, {"x": 1}, widths={"名前": r"8\zw"})
    assert read(path)[0] == r"\begin{tabular}{>{\raggedright\arraybackslash}p{8\zw}r}"


def test_single_column_groups_have_no_rule(tmp_path):
    """1列だけの上の段(長い名前を2段に折った見出し)には罫線を引かない。"""
    table = pd.DataFrame({"要因": ["a"], "x(y)": [1.0]})
    path = tmp_path / "t.tex"
    write_latex(table, path, {"x(y)": 1}, groups={"x(y)": ("x", "(y)")})
    assert read(path)[:5] == [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r" & \multicolumn{1}{c}{x} \\",
        r"要因 & (y) \\",
        r"\midrule",
    ]


def test_row_groups_put_group_heading_rows(tmp_path):
    """「区分：名前」の行は、区分が変わるところに区分だけの行を入れ、名前を字下げして書く(CSV の値は変えない)。"""
    table = pd.DataFrame({"要因": ["定数項", "ラグ：a", "ラグ：b", "外生：c", "合計"], "x": [1.0, 2.0, 3.0, 4.0, 10.0]})
    path = tmp_path / "t.tex"
    write_latex(table, path, {"x": 1}, row_groups="要因")
    assert read(path)[4:-2] == [
        r"定数項 & 1.0 \\",
        r"\multicolumn{2}{l}{ラグ} \\",
        r"\hspace*{1\zw}a & 2.0 \\",
        r"\hspace*{1\zw}b & 3.0 \\",
        r"\multicolumn{2}{l}{外生} \\",
        r"\hspace*{1\zw}c & 4.0 \\",
        r"合計 & 10.0 \\",
    ]
    assert table["要因"].tolist()[1] == "ラグ：a"


def test_row_groups_must_name_an_existing_column(tmp_path):
    with pytest.raises(ValueError, match="区分"):
        write_latex(pd.DataFrame({"x": [1.0]}), tmp_path / "t.tex", {"x": 1}, row_groups="要因")
