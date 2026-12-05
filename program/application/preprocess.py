"""preprocess 段階：変数のプラグインから過去の系列を作り、全変数に同じ手順を当てて保存する。

Research-Spec.md 2章の前処理の1.〜4.(変数ごとに違う処理)はプラグインが受け持ち、
5.〜7.(季節調整、自然対数の100倍、ダミー変数の作成)はここで全変数に同じ順に当てる。
部品(transforms/、file_io/)は実装が1つのため ports で宣言せず、main.py から関数として受け取る。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from application.ports import (
    DataSource,
    ProjectedVariablePlugin,
    SeasonalAdjustment,
    TreatmentVariablePlugin,
    VariablePlugin,
)
from core.dummies import DUMMIES, Dummy
from core.timeline import FULL_SAMPLE
from core.variable_spec import QS_SIGNIFICANCE, Form, Role, Seasonal


@dataclass(frozen=True)
class Processed:
    """前処理の結果(README 3章 data/processed/)。

    Attributes:
        levels: 季節調整をかけた後の元の水準の値。ダミー変数を除く。
        model: モデルに入れる形の値。ダミー変数を含む。
        seasonal: 変数ごとの季節調整の記録(索引は変数の名前)。ダミー変数を除く。構成要素に自分で季節調整を
            かけた変数は、その結果を「変数の名前:構成要素の名前」の行として、変数の行の後に加える。
        excluded: 構成要素を合成するときに値がなく外した構成要素とその重み(列は EXCLUDED_COLUMNS。
            VariablePlugin.excluded_components を、変数・構成要素・四半期の1行ずつに並べたもの)。
    """

    levels: pd.DataFrame
    model: pd.DataFrame
    seasonal: pd.DataFrame
    excluded: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=list(EXCLUDED_COLUMNS)))


EXCLUDED_COLUMNS = ("variable", "component", "quarter", "weight")
"""excluded の列。weight は外した重み(全構成要素の合計に占める割合。0〜1)。"""

SEASONAL_COLUMNS = ("seasonal", "qs_pvalue", "adjusted", "arima_model", "log_transform", "outliers")
"""seasonal の列。X-13ARIMA-SEATS を走らせなかった変数は、qs_pvalue 以降を空にする。"""


def run(
    plugins: Sequence[VariablePlugin],
    sources: Mapping[str, DataSource],
    seasonal_adjust: Callable[[pd.Series], SeasonalAdjustment],
    log100: Callable[[pd.Series], pd.Series],
    dummy_series: Callable[[Dummy, pd.PeriodIndex], pd.Series],
    write: Callable[[Processed], None],
) -> Processed:
    """全変数の前処理をして保存する。

    Args:
        plugins: 登録された変数のプラグイン。この順に列を並べ、ダミー変数を後ろに足す。
        sources: 取得先の名前 → 取得先。
        seasonal_adjust: X-13ARIMA-SEATS をかける処理。
        log100: 自然対数の100倍をとる処理。
        dummy_series: ダミー変数の0/1の系列を作る処理。
        write: 結果を data/processed/ に書く処理。
    """
    check_plugins(plugins, sources)
    levels: dict[str, pd.Series] = {}
    model: dict[str, pd.Series] = {}
    records: dict[str, dict[str, object]] = {}
    excluded: list[pd.DataFrame] = []
    for plugin in plugins:
        spec = plugin.spec
        own = {name: sources[name] for name in plugin.sources}
        history = _cut_to_full_sample(plugin.build_history(own), spec.name)
        level, records[spec.name] = _adjust(history, spec.seasonal, seasonal_adjust)
        for component, result in plugin.component_adjustments.items():
            records[f"{spec.name}:{component}"] = _record(Seasonal.X13, result, applied=True)
        excluded.append(_excluded_rows(spec.name, plugin.excluded_components))
        levels[spec.name] = level
        model[spec.name] = log100(level) if spec.form is Form.LOG100 else level
    for dummy in DUMMIES:
        model[dummy.spec.name] = dummy_series(dummy, FULL_SAMPLE)
    processed = Processed(
        levels=pd.DataFrame(levels, index=FULL_SAMPLE),
        model=pd.DataFrame(model, index=FULL_SAMPLE),
        seasonal=pd.DataFrame.from_dict(records, orient="index", columns=list(SEASONAL_COLUMNS)),
        excluded=pd.concat(excluded, ignore_index=True)[list(EXCLUDED_COLUMNS)],
    )
    write(processed)
    return processed


def _excluded_rows(name: str, table: pd.DataFrame) -> pd.DataFrame:
    """excluded_components の表(四半期 × 構成要素)を、構成要素・四半期の順の1行ずつにする。外していない欄は除く。"""
    rows = [
        {"variable": name, "component": str(component), "quarter": quarter, "weight": float(weight)}
        for component in table.columns
        for quarter, weight in table[component].dropna().items()
    ]
    return pd.DataFrame(rows, columns=list(EXCLUDED_COLUMNS))


def check_plugins(plugins: Sequence[VariablePlugin], sources: Mapping[str, DataSource]) -> None:
    """登録されたプラグインが決まりに合うかを、系列を作る前に確かめる(README 3章 ports.py)。

    - 1つ以上登録されている。
    - 外生変数は ProjectedVariablePlugin、処置変数は TreatmentVariablePlugin で実装されている。
    - 変数の名前が、ほかの変数ともダミー変数とも重ならない。
    - ダミー変数(0/1)をプラグインで作らない(core.dummies の一覧で作る)。
    - 宣言した取得先がすべてある。
    """
    if not plugins:
        raise ValueError("変数のプラグインが1つも登録されていない")
    names = [d.spec.name for d in DUMMIES]
    for plugin in plugins:
        spec = plugin.spec
        if spec.role is Role.EXOGENOUS and not isinstance(plugin, ProjectedVariablePlugin):
            raise TypeError(f"{spec.name}: 外生変数は ProjectedVariablePlugin で実装する")
        if spec.role is Role.TREATMENT and not isinstance(plugin, TreatmentVariablePlugin):
            raise TypeError(f"{spec.name}: 処置変数は TreatmentVariablePlugin で実装する")
        if spec.is_dummy:
            raise ValueError(f"{spec.name}: ダミー変数はプラグインにせず core.dummies に置く")
        if spec.name in names:
            raise ValueError(f"変数の名前が重なっている：{spec.name}")
        names.append(spec.name)
        missing = [name for name in plugin.sources if name not in sources]
        if missing:
            raise ValueError(f"{spec.name}: 取得先がない：{', '.join(missing)}")


def _cut_to_full_sample(history: pd.Series, name: str) -> pd.Series:
    """全期間(1994Q1〜2026Q2)に切り、欠けがないかを確かめる。

    季節調整も、全期間に切ってからかける(3章「自分でかける場合の決まり」)。
    """
    if history.name != name:
        raise ValueError(f"{name}: build_history の系列の名前が {history.name} になっている")
    if not isinstance(history.index, pd.PeriodIndex) or history.index.freqstr != FULL_SAMPLE.freqstr:
        raise ValueError(f"{name}: build_history の系列が四半期の PeriodIndex でない")
    if history.index.has_duplicates:
        raise ValueError(f"{name}: build_history の系列の四半期が重なっている")
    cut = history.reindex(FULL_SAMPLE)
    missing = cut.index[cut.isna()]
    if len(missing):
        shown = ", ".join(str(q) for q in missing[:5]) + (" ほか" if len(missing) > 5 else "")
        raise ValueError(f"{name}: 全期間のうち値のない四半期がある({len(missing)}期：{shown})")
    return cut.astype(float)


def _adjust(
    history: pd.Series,
    seasonal: Seasonal,
    seasonal_adjust: Callable[[pd.Series], SeasonalAdjustment],
) -> tuple[pd.Series, dict[str, object]]:
    """季節調整の区分に従って季節調整をかけ、記録とともに返す(3章「季節調整」)。"""
    record: dict[str, object] = dict.fromkeys(SEASONAL_COLUMNS)
    record["seasonal"] = seasonal.value
    if seasonal in (Seasonal.PUBLISHED, Seasonal.COMPONENTS, Seasonal.NONE):
        record["adjusted"] = False
        return history, record
    result = seasonal_adjust(history)
    if not result.adjusted.index.equals(history.index):
        raise ValueError(f"{history.name}: 季節調整の前後で四半期が食い違う")
    apply = seasonal is Seasonal.X13 or result.qs_pvalue < QS_SIGNIFICANCE
    level = result.adjusted.rename(history.name) if apply else history
    return level, _record(seasonal, result, applied=apply)


def _record(seasonal: Seasonal, result: SeasonalAdjustment, *, applied: bool) -> dict[str, object]:
    """X-13ARIMA-SEATS を走らせた系列の、季節調整の記録の1行。"""
    return {
        "seasonal": seasonal.value,
        "qs_pvalue": result.qs_pvalue,
        "adjusted": applied,
        "arima_model": result.arima_model,
        "log_transform": result.log_transform,
        "outliers": " ".join(result.outliers),
    }
