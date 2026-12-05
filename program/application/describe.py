"""describe 段階：推定より前の段階(preprocess まで)の結果を、論文の図表にする(README 3章)。

- 処理済みのデータから、変数ごとの記述統計(summary.csv)と、役割ごとの時系列の図を作る。
- 記述統計、季節調整の結果(seasonal.csv)、ダミー変数の一覧を、論文に入れる LaTeX の表にする。
- 構成要素を合成するときに値がなく外した構成要素とその重み(excluded_components.csv)を、変数ごとに2つの
  LaTeX の表にする(Research-Spec.md 6.3節の「値がない国・期間の扱い」の限界)。
- 推定より後の段階の結果は扱わない(report が受け持つ)。

表の中身(どの統計量を、どの変数について、何桁で載せるか)と、図の背景に塗る期間はここで決める。
描画・LaTeX・CSV の部品は実装が1つのため ports で宣言せず、main.py から関数として受け取る。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from core.dummies import DUMMIES
from core.timeline import SELECTION, TEST
from core.variable_spec import Form, Role, Seasonal, VariableSpec

SUMMARY_COLUMNS = (
    "label",
    "role",
    "unit",
    "form",
    "start",
    "end",
    "n",
    "mean",
    "sd",
    "min",
    "max",
    "diff_mean",
    "diff_sd",
)
"""summary.csv の列。mean〜max は元の水準(levels.csv)、diff_mean・diff_sd はモデルに入れる形
(model.csv)の前期差。前期差は、自然対数の100倍の変数ではおおよその前期比(%)、水準の変数では
前期差(元の単位。% の変数なら %ポイント)になる。標準偏差は n−1 で割る(metrics.py の step_sd と同じ)。
"""


@dataclass(frozen=True)
class Span:
    """図の背景に色を付ける期間。"""

    label: str
    start: pd.Period
    end: pd.Period


SPANS: tuple[Span, ...] = (
    Span("選定期間", SELECTION[0], SELECTION[-1]),
    Span("テスト期間", TEST[0], TEST[-1]),
)
"""図の背景に示す期間(Research-Spec.md 4章)。"""

FIGURES: dict[Role, str] = {
    Role.ENDOGENOUS: "endogenous",
    Role.EXOGENOUS: "exogenous",
    Role.TREATMENT: "treatment",
}
"""役割ごとの図のファイル名(拡張子を除く)。"""


@dataclass(frozen=True)
class Table:
    """論文に入れる LaTeX の表の中身。

    Attributes:
        name: ファイル名(拡張子を除く)。
        table: 載せる表。列名は日本語の見出しで、索引は書かない。
        decimals: 数値の列の見出し → 小数の桁数(行ごとに変えるときは桁数の並び)。丸めるのは LaTeX の部品が行う。
        lower_bounds: 列の見出し → 下限。下限より小さい値は「<下限」と書く。
        groups: 列の見出し → (上の段, 下の段)。LaTeX の見出しを2段にする列(CSV の列の名前は変えない)。
        widths: 列の見出し → 列の幅(LaTeX の長さ)。その幅で折り返す列。
        row_groups: 「区分：名前」の値を、区分の見出しの行と字下げした名前に分けて書く列(CSV の値は変えない)。
    """

    name: str
    table: pd.DataFrame
    decimals: Mapping[str, int | Sequence[int]]
    lower_bounds: Mapping[str, float] = field(default_factory=dict)
    groups: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    widths: Mapping[str, str] = field(default_factory=dict)
    row_groups: str | None = None


_FORM_SHORT = {Form.LOG100: "対数×100", Form.LEVEL: "水準"}
"""記述統計の表の「モデルに入れる形」の短い書き方。"""

_SEASONAL_SHORT = {
    Seasonal.PUBLISHED: "公表値",
    Seasonal.X13: "自分でかける",
    Seasonal.QS_TEST: "検定で決める",
    Seasonal.COMPONENTS: "構成要素ごと",
    Seasonal.NONE: "かけない",
}
"""季節調整の表の区分の短い書き方。区分の正確な説明は本文に書く。"""

_DECIMALS = 2
"""記述統計の表の小数の桁数。"""

_PVALUE_DECIMALS = 4
"""季節調整の表の QS検定の p 値の小数の桁数。x13as が出す桁数(小数4桁)と同じ。"""

_PVALUE_LOWER_BOUND = 1e-4
"""QS検定の p 値を「<0.0001」と書く境目。x13as は小数4桁で出すため、0.0000 は 0.00005 未満を表す。"""


def summarize(
    levels: pd.DataFrame, model: pd.DataFrame, specs: Sequence[VariableSpec]
) -> pd.DataFrame:
    """変数ごとの記述統計(summary.csv の表)。行は specs の順、索引は変数の名前。"""
    _check_columns(levels, specs, "levels")
    _check_columns(model, specs, "model")
    rows = {}
    for spec in specs:
        level = levels[spec.name]
        diff = model[spec.name].diff().dropna()
        rows[spec.name] = (
            spec.label,
            spec.role.value,
            spec.unit,
            spec.form.value,
            str(level.index[0]),
            str(level.index[-1]),
            len(level),
            level.mean(),
            level.std(ddof=1),
            level.min(),
            level.max(),
            diff.mean(),
            diff.std(ddof=1),
        )
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(SUMMARY_COLUMNS))


def summary_table(summary: pd.DataFrame, specs: Sequence[VariableSpec]) -> Table:
    """記述統計の LaTeX の表。期間と観測数は全変数で同じため、表には載せず本文に書く。"""
    forms = {spec.name: _FORM_SHORT[spec.form] for spec in specs}
    table = pd.DataFrame(
        {
            "変数": summary["label"],
            "役割": summary["role"],
            "単位": summary["unit"],
            "形": summary.index.map(forms),
            "平均": summary["mean"],
            "標準偏差": summary["sd"],
            "最小": summary["min"],
            "最大": summary["max"],
            "前期差の平均": summary["diff_mean"],
            "前期差の標準偏差": summary["diff_sd"],
        }
    )
    numeric = ("平均", "標準偏差", "最小", "最大", "前期差の平均", "前期差の標準偏差")
    # 列が多く論文の幅に収まらないので、見出しを2段にして短くし、長い変数の名前は折り返す
    groups = {
        **{c: ("元の単位", c) for c in ("平均", "標準偏差", "最小", "最大")},
        "前期差の平均": ("前期差", "平均"),
        "前期差の標準偏差": ("前期差", "標準偏差"),
    }
    widths = {"変数": SUMMARY_NAME_WIDTH, "単位": SUMMARY_UNIT_WIDTH}
    return Table("summary", table, dict.fromkeys(numeric, _DECIMALS), groups=groups, widths=widths)


SUMMARY_NAME_WIDTH = r"11\zw"
"""記述統計の表の、変数の名前の列の幅。"""

SUMMARY_UNIT_WIDTH = r"8\zw"
"""記述統計の表の、単位の列の幅(処置変数の単位の説明が長いため、折り返す)。"""

SEASONAL_OUTLIER_WIDTH = r"9\zw"
"""季節調整の表の、外れ値の列の幅(外れ値が多い行だけ長くなるため、折り返す)。"""


def seasonal_table(seasonal: pd.DataFrame, specs: Sequence[VariableSpec]) -> Table:
    """季節調整の結果の LaTeX の表。構成要素の行は「変数の日本語の名前(構成要素の名前)」とする。"""
    labels = {spec.name: spec.label for spec in specs}
    names = []
    for name in seasonal.index:
        variable, _, component = name.partition(":")
        if variable not in labels:
            raise ValueError(f"seasonal に、宣言にない変数の行がある：{name}")
        names.append(f"{labels[variable]}({component})" if component else labels[variable])
    table = pd.DataFrame(
        {
            "変数": names,
            "区分": [_SEASONAL_SHORT[Seasonal(v)] for v in seasonal["seasonal"]],
            "QS検定のp値": seasonal["qs_pvalue"].to_numpy(),
            "自分でかけたか": ["かけた" if v else "かけない" for v in seasonal["adjusted"]],
            "ARIMAモデル": seasonal["arima_model"].to_numpy(),
            "対数": [_yes_no(v, "とった", "とらない") for v in seasonal["log_transform"]],
            "外れ値": seasonal["outliers"].to_numpy(),
        }
    )
    column = "QS検定のp値"
    return Table(
        "seasonal",
        table,
        {column: _PVALUE_DECIMALS},
        {column: _PVALUE_LOWER_BOUND},
        widths={"変数": SUMMARY_NAME_WIDTH, "外れ値": SEASONAL_OUTLIER_WIDTH},
    )


def dummy_table() -> Table:
    """ダミー変数の一覧の LaTeX の表(Research-Spec.md 6.3節の2.・3.)。1とする四半期の決め方は本文に書く。"""
    table = pd.DataFrame(
        {
            "ダミー変数": [d.spec.label for d in DUMMIES],
            "基準とする日": [f"{d.day.year}年{d.day.month}月{d.day.day}日" for d in DUMMIES],
            "基準とする日の出来事": [d.basis for d in DUMMIES],
            "1とする四半期": [str(d.quarter) for d in DUMMIES],
        }
    )
    return Table("dummies", table, {})


_WEIGHT_DECIMALS = 2
"""外した重みの表の小数の桁数(%)。"""


def _ranges(periods: Sequence[pd.Period]) -> list[tuple[pd.Period, pd.Period]]:
    """並んだ四半期を、続いている区間ごとの(最初, 最後)にまとめる。"""
    out: list[tuple[pd.Period, pd.Period]] = []
    for period in sorted(periods):
        if out and period == out[-1][1] + 1:
            out[-1] = (out[-1][0], period)
        else:
            out.append((period, period))
    return out


def _span(start: pd.Period, end: pd.Period) -> str:
    return str(start) if start == end else f"{start}〜{end}"


def excluded_tables(excluded: pd.DataFrame, specs: Sequence[VariableSpec]) -> list[Table]:
    """値がなく外した構成要素の表を、変数ごとに2つ作る。

    - excluded_<変数>：構成要素ごとに、外した期間と、その間の重み(%)の最小・最大。
    - excluded_<変数>_periods：外した構成要素の組と重みが同じ四半期をまとめた区間ごとに、構成要素ごとの重みと合計。
      重みは年ごとに変わるため、年が変わるところでも区間を分ける。
    """
    labels = {spec.name: spec.label for spec in specs}
    unknown = sorted(set(excluded["variable"]) - set(labels))
    if unknown:
        raise ValueError(f"excluded に、宣言にない変数の行がある：{unknown}")
    tables = []
    for name in [spec.name for spec in specs if spec.name in set(excluded["variable"])]:
        rows = excluded[excluded["variable"] == name]
        components = list(dict.fromkeys(rows["component"]))
        summary = []
        for component in components:
            part = rows[rows["component"] == component]
            summary.append(
                {
                    "構成要素": component,
                    "外した期間": "・".join(_span(a, b) for a, b in _ranges(list(part["quarter"]))),
                    "重みの最小(%)": part["weight"].min() * 100,
                    "重みの最大(%)": part["weight"].max() * 100,
                }
            )
        tables.append(
            Table(
                f"excluded_{name}",
                pd.DataFrame(summary),
                {"重みの最小(%)": _WEIGHT_DECIMALS, "重みの最大(%)": _WEIGHT_DECIMALS},
            )
        )

        wide = rows.pivot(index="quarter", columns="component", values="weight")[components].sort_index() * 100
        wide["合計"] = wide.sum(axis=1)
        groups: list[tuple[pd.Period, pd.Period, pd.Series]] = []
        for quarter, values in wide.iterrows():
            same = (
                groups
                and quarter == groups[-1][1] + 1
                and quarter.year == groups[-1][1].year
                and values.equals(groups[-1][2])
            )
            if same:
                groups[-1] = (groups[-1][0], quarter, values)
            else:
                groups.append((quarter, quarter, values))
        periods = pd.DataFrame(
            [{"期間": _span(a, b), **{f"{c}(%)": v[c] for c in components}, "合計(%)": v["合計"]} for a, b, v in groups]
        )
        decimals = {c: _WEIGHT_DECIMALS for c in periods.columns if c != "期間"}
        tables.append(Table(f"excluded_{name}_periods", periods, decimals))
    return tables


def run(
    specs: Sequence[VariableSpec],
    levels: pd.DataFrame,
    model: pd.DataFrame,
    seasonal: pd.DataFrame,
    excluded: pd.DataFrame,
    plot: Callable[[str, pd.DataFrame, Sequence[VariableSpec], Sequence[Span]], None],
    write_summary: Callable[[pd.DataFrame], None],
    write_table: Callable[[Table], None],
) -> pd.DataFrame:
    """記述統計・図・表を作って保存する。

    Args:
        specs: 変数の宣言(ダミー変数を除く)。この順に表の行と図の枠を並べる。
        levels: levels.csv の表。
        model: model.csv の表。
        seasonal: seasonal.csv の表。
        excluded: excluded_components.csv の表。
        plot: 図の名前、その役割の変数の元の水準、その宣言、背景に示す期間を受け取って図を書く。
        write_summary: summary.csv を書く。
        write_table: LaTeX の表を書く。

    Returns:
        summary.csv の表。
    """
    summary = summarize(levels, model, specs)
    write_summary(summary)
    for role, name in FIGURES.items():
        members = [spec for spec in specs if spec.role is role]
        if members:
            plot(name, levels[[spec.name for spec in members]], members, SPANS)
    tables = [summary_table(summary, specs), seasonal_table(seasonal, specs), dummy_table()]
    for table in tables + excluded_tables(excluded, specs):
        write_table(table)
    return summary


def _check_columns(table: pd.DataFrame, specs: Sequence[VariableSpec], where: str) -> None:
    missing = [spec.name for spec in specs if spec.name not in table.columns]
    if missing:
        raise ValueError(f"{where} に、宣言した変数の列がない：{missing}")
    if table.isna().any().any():
        raise ValueError(f"{where} に欠けた値がある")


def _yes_no(value: object, yes: str, no: str) -> str:
    """真偽の値を言葉にする。X-13ARIMA-SEATS を走らせなかった変数(欠けた値)は空にする。"""
    if pd.isna(value):
        return ""
    return yes if bool(value) else no
