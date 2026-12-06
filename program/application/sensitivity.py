"""sensitivity 段階：感度分析(README 3章、Research-Spec.md 5章・7.4.4節・7.6節)。

推定はやり直さず、forecast が保存した推定の結果(fit.nc)を読み直して、本体と同じパラメータの組と将来の誤差で
予測だけをやり直す。予測と事後計算は forecast と同じ projection が行い、処置変数を替える場合の入力は
scenarios と同じ scenario_inputs が作る。

場合(Case)は次の12通り。名前は結果を書くフォルダの名前にもなる。

- shares_low・shares_high：官の負担割合の低め・高め(5章の感度分析の1.・2.)。
- front_loaded：官の投資を前の年度に厚くする場合(同じく3.)。
- supplementary_<倍率>：2026年度に科学技術振興費の補正予算があった場合(同じく4.)。2026年度の当初予算に倍率を
  掛けた額の4分の1を、2026Q2〜2027Q1 の産業向け政府支出に足す。2026Q2 の値は、処置変数のプラグインが
  2026年度の水準とする値(levels)と、予測の最初のラグに用いる推定の結果の過去の値の両方を替える。
- elasticity_<値>・elasticity_low・elasticity_high：税収弾性値を、比べる値(1.2と1.0)と推定値の信頼区間の
  両端にした場合(7.6節)。推定した e0 と e1 の比を保ったまま、合計をその値にする。
- var_only_debt：シナリオBの債務残高を予算の制約で置き換えない場合(付録。7.6節「比べるために示すもの」)。
  この場合では、VARだけの差が大きくなる理由の確かめ(7.6節「VARだけの差が大きくなる理由の確かめ」)の
  4つの表も書く(debt_drivers。式は core の drivers、期間は core の timeline)。
- no_clip_in_var：日銀保有割合をVARの中で切り詰めない場合(7.4.4節)。
- same_holdings_as_a：シナリオBでも日銀の保有額をAと同じとする場合(7.4.4節)。

始める前に、読み込んだ fit.nc の sha256 が forecast の記録(results/forecast/meta.json)と同じかを確かめ
(projection.check_fit)、違えば止める。場合ごとに、その sha256 と替えた値を meta.json に書く。report も同じ照合をする。

書き出しの部品は実装が1つのため ports で宣言せず、main.py から Outputs として受け取る。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import xarray as xr

from application import projection, scenario_inputs, scenarios
from application.ports import FACTOR_TREATMENT, DataSource, FittedModel, VariablePlugin, factor_name
from core import accounting as ac
from core import drivers
from core.timeline import DEBT_TERM_PERIODS, REFIT_EXCLUSIONS
from core.dummies import Dummy
from core.scenario import Category, Destination
from core.variable_spec import Form, Role, VariableSpec


@dataclass(frozen=True)
class Settings:
    """感度分析で替える値(run.toml の [sensitivity])。

    Attributes:
        shares_low, shares_high: 区分ごとの官の負担割合の低め・高め。
        first_weight, last_weight: 官の投資を前の年度に厚くする場合の重み。
        supplementary_ratios: 2026年度の科学技術振興費の当初予算に掛ける「補正予算÷当初予算」の倍率。
        reference_elasticities: 推定値と比べる税収弾性値(1.2と1.0)。
    """

    shares_low: Mapping[Category, float]
    shares_high: Mapping[Category, float]
    first_weight: float
    last_weight: float
    supplementary_ratios: tuple[float, ...]
    reference_elasticities: tuple[float, ...]


@dataclass(frozen=True)
class Case:
    """感度分析の1つの場合。

    Attributes:
        name: 場合の名前(結果を書くフォルダの名前)。
        description: 何を替えたか(meta.json に書く)。
        record: 替えた値(meta.json に書く)。
        treatment: 処置変数を替える場合の入力。None なら本体の treatment.csv を用いる。
        levels: 処置変数の2026年度の水準を替える場合の過去の系列。None なら本体の levels.csv を用いる。
        history: 予測の最初のラグに用いる推定の結果の過去の値を差し替える値(モデルに入れる形)。
        elasticity: 税収弾性値を替える場合の値。None なら推定した値を用いる。
        options: 予測の仕方の切り替え。
        drivers: VARだけの差が大きくなる理由の確かめの表も書くか(var_only_debt だけ)。
    """

    name: str
    description: str
    record: Mapping[str, object] = field(default_factory=dict)
    treatment: scenario_inputs.TreatmentInputs | None = None
    levels: pd.DataFrame | None = None
    history: pd.DataFrame | None = None
    elasticity: projection.Elasticity | None = None
    options: projection.ProjectionOptions = projection.ProjectionOptions()
    drivers: bool = False


@dataclass(frozen=True)
class Outputs:
    """sensitivity が書くもの(results/sensitivity/<場合の名前>/)。どれも場合の名前を最初の引数に取る。

    Attributes:
        write_paths: 組・四半期・年度ごとの値(projection.project の Dataset)。
        write_summary: 要約(projection.summarize の表)。
        write_bounds: 範囲の端に当たった経路の割合(projection.bounds の表)。
        write_treatment: 処置変数を替えた場合の値の内訳(scenarios.treatment_table の形)。
        write_addon_annual: 処置変数を替えた場合の上乗せ分の年度ごとの額。
        write_meta: 読み込んだ fit.nc の sha256 と、替えた値。
        write_drivers: VARだけの差が大きくなる理由の確かめの表(表の名前 DRIVER_TABLES の1つと表を受け取る)。
    """

    write_paths: Callable[[str, xr.Dataset], None]
    write_summary: Callable[[str, pd.DataFrame], None]
    write_bounds: Callable[[str, pd.DataFrame], None]
    write_treatment: Callable[[str, pd.DataFrame], None]
    write_addon_annual: Callable[[str, pd.DataFrame], None]
    write_meta: Callable[[str, Mapping], None]
    write_drivers: Callable[[str, str, pd.DataFrame], None]


def cases(
    settings: Settings,
    plugins: Sequence[VariablePlugin],
    levels: pd.DataFrame,
    sources: Mapping[str, DataSource],
    fit: FittedModel,
    elasticity_record: Mapping,
    science_budget: float,
    log100: Callable[[pd.Series], pd.Series],
) -> list[Case]:
    """感度分析の場合を、決まった順にすべて作る。

    Args:
        settings: 替える値。
        plugins: 登録したすべての変数のプラグイン。処置変数のものを使う。
        levels: 季節調整をかけた後の、元の水準の過去の系列(levels.csv)。
        sources: 取得先。scenario_inputs と処置変数のプラグインの取得先を含む。
        fit: 読み直した推定の結果。補正予算の場合に、過去の値を差し替えた写しを作る。
        elasticity_record: 税収弾性値の推定の結果(tax_elasticity.json)。
        science_budget: 2026年度の科学技術振興費の当初予算(兆円)。
        log100: モデルに入れる形にする部品。
    """
    treatments = scenarios.treatment_plugins(plugins)
    growth = scenario_inputs.outlook_growth(sources)
    items = scenario_inputs.roadmap_items(sources)
    frameworks = scenario_inputs.existing_frameworks(sources)

    def treatment(case_levels: pd.DataFrame = levels, **kwargs) -> scenario_inputs.TreatmentInputs:
        return scenario_inputs.treatment_paths(treatments, case_levels, sources, growth, items, frameworks, **kwargs)

    out = [
        Case(
            "shares_low",
            "官の負担割合の低め",
            {"shares": _shares_record(settings.shares_low)},
            treatment=treatment(shares=settings.shares_low),
        ),
        Case(
            "shares_high",
            "官の負担割合の高め",
            {"shares": _shares_record(settings.shares_high)},
            treatment=treatment(shares=settings.shares_high),
        ),
        Case(
            "front_loaded",
            "官の投資を前の年度に厚くする場合",
            {"first_weight": settings.first_weight, "last_weight": settings.last_weight},
            treatment=treatment(first_weight=settings.first_weight, last_weight=settings.last_weight),
        ),
    ]

    spending = _industry_spending(treatments)
    for ratio in settings.supplementary_ratios:
        amount = science_budget * ratio
        case_levels = levels.copy()
        case_levels.loc[projection.ORIGIN, spending.name] += amount / 4
        out.append(
            Case(
                f"supplementary_{ratio:g}",
                "2026年度に科学技術振興費の補正予算があった場合",
                {
                    "ratio": ratio,
                    "science_budget_2026": science_budget,
                    "supplementary": amount,
                    "added_per_quarter": amount / 4,
                },
                treatment=treatment(case_levels),
                levels=case_levels,
                history=_origin_history(fit, case_levels, spending, log100),
            )
        )

    e0, e1 = float(elasticity_record["e0"]), float(elasticity_record["e1"])
    tax_to_gdp = float(elasticity_record["tax_to_gdp"])
    totals = [(f"{e:g}", e) for e in settings.reference_elasticities]
    totals += [("low", float(elasticity_record["e_low"])), ("high", float(elasticity_record["e_high"]))]
    for label, total in totals:
        a, b = ac.rescale_elasticity(e0, e1, total)
        out.append(
            Case(
                f"elasticity_{label}",
                "税収弾性値を替えた場合",
                {"e": total, "e0": a, "e1": b, "tax_to_gdp": tax_to_gdp},
                elasticity=projection.Elasticity(e0=a, e1=b, tax_to_gdp=tax_to_gdp),
            )
        )

    out += [
        Case(
            "var_only_debt",
            "シナリオBの債務残高を予算の制約で置き換えない場合(付録)",
            options=projection.ProjectionOptions(replace_debt_b=False),
            drivers=True,
        ),
        Case(
            "no_clip_in_var",
            "日銀保有割合をVARの中で切り詰めない場合",
            options=projection.ProjectionOptions(clip_in_var=False),
        ),
        Case(
            "same_holdings_as_a",
            "シナリオBでも日銀の保有額をAと同じとする場合",
            options=projection.ProjectionOptions(same_holdings_as_a=True),
        ),
    ]
    names = [c.name for c in out]
    if len(set(names)) != len(names):
        raise ValueError(f"場合の名前が重なっている：{names}")
    if names != case_names(settings):
        raise ValueError(f"場合の名前が case_names と食い違う：{names}")
    return out


def case_names(settings: Settings) -> list[str]:
    """設定から決まる場合の名前を、cases と同じ順に並べる。report が、感度分析の結果がそろっているかを確かめるのに使う。"""
    return [
        "shares_low",
        "shares_high",
        "front_loaded",
        *(f"supplementary_{ratio:g}" for ratio in settings.supplementary_ratios),
        *(f"elasticity_{e:g}" for e in settings.reference_elasticities),
        "elasticity_low",
        "elasticity_high",
        "var_only_debt",
        "no_clip_in_var",
        "same_holdings_as_a",
    ]


def select(all_cases: Sequence[Case], names: Sequence[str]) -> list[Case]:
    """名前で場合を選ぶ。names が空ならすべて。知らない名前があれば止める。"""
    if not names:
        return list(all_cases)
    known = {c.name: c for c in all_cases}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"知らない場合の名前：{unknown}。選べるのは {list(known)}")
    return [c for c in all_cases if c.name in names]


def run(
    fit: FittedModel,
    fit_hash: str,
    forecast_hash: str,
    specs: Sequence[VariableSpec],
    plugins: Sequence[VariablePlugin],
    levels: pd.DataFrame,
    sources: Mapping[str, DataSource],
    exogenous: pd.DataFrame,
    treatment: pd.DataFrame,
    elasticity_record: Mapping,
    data: pd.DataFrame,
    settings: Settings,
    science_budget: float,
    input_hashes: Mapping[str, str],
    log100: Callable[[pd.Series], pd.Series],
    dummy_series: Callable[[Dummy, pd.PeriodIndex], pd.Series],
    outputs: Outputs,
    names: Sequence[str] = (),
    report: Callable[[str], None] = lambda message: None,
) -> None:
    """感度分析の場合ごとに予測し直し、結果を書く。

    Args:
        fit: fit.nc から読み直した推定の結果。
        fit_hash: 読み込んだ fit.nc の sha256。
        forecast_hash: forecast が meta.json に記録した fit.nc の sha256。
        specs: 推定に用いた変数(ダミー変数を除く)の宣言。
        plugins: 登録したすべての変数のプラグイン。
        levels: 季節調整をかけた後の、元の水準の過去の系列(levels.csv)。
        sources: 取得先。2026Q2時点で固定する値と、処置変数を替える場合の入力に用いる。
        exogenous: 外生変数の予測期間の値(exogenous.csv。どの場合も同じ)。
        treatment: 本体の処置変数の値の内訳(treatment.csv の形)。
        elasticity_record: 税収弾性値の推定の結果(tax_elasticity.json)。
        data: 推定に用いたデータ(model.csv)。VARだけの差が大きくなる理由の確かめに用いる。
        settings: 替える値。
        science_budget: 2026年度の科学技術振興費の当初予算(兆円)。
        input_hashes: 入力ファイルの名前から sha256 への対応(meta.json に書く)。
        log100, dummy_series: モデルに入れる形にする部品。
        outputs: 書き出す先。
        names: 回す場合の名前。空ならすべて(本番はすべて回す)。

    Raises:
        projection.FitMismatchError: 読み込んだ fit.nc が、forecast の記録と違う場合。
    """
    projection.check_fit(fit_hash, forecast_hash)
    base = projection.interest_base(levels, sources)
    main_elasticity = projection.Elasticity(
        e0=float(elasticity_record["e0"]),
        e1=float(elasticity_record["e1"]),
        tax_to_gdp=float(elasticity_record["tax_to_gdp"]),
    )
    main_treatments = projection.scenario_treatments(treatment)
    forms = {s.name: s.form for s in specs}
    chosen = select(cases(settings, plugins, levels, sources, fit, elasticity_record, science_budget, log100), names)

    for case in chosen:
        report(f"{case.name}：{case.description}")
        treatments = main_treatments
        if case.treatment is not None:
            table = scenarios.treatment_table(case.treatment)
            treatments = projection.scenario_treatments(table)
            outputs.write_treatment(case.name, table)
            outputs.write_addon_annual(case.name, case.treatment.addon_annual)
        inputs = projection.ProjectionInputs(exogenous=exogenous, treatments=treatments)
        case_fit = fit if case.history is None else fit.with_history(case.history)
        case_levels = levels if case.levels is None else case.levels
        elasticity = main_elasticity if case.elasticity is None else case.elasticity
        dataset = projection.project(
            case_fit, specs, case_levels, inputs, base, elasticity, log100, dummy_series, case.options
        )
        outputs.write_paths(case.name, dataset)
        outputs.write_summary(case.name, projection.summarize(dataset, forms))
        outputs.write_bounds(case.name, projection.bounds(dataset, case_levels))
        outputs.write_meta(
            case.name,
            {
                "fit_sha256": fit_hash,
                "case": case.name,
                "description": case.description,
                "changed": dict(case.record),
                "options": asdict(case.options),
                "elasticity": asdict(elasticity),
                "interest_base": asdict(base),
                "inputs": dict(input_hashes),
            },
        )
        if case.drivers:
            report("VARだけの差が大きくなる理由の確かめ")
            parts = projection.decompose_scenarios(
                case_fit, specs, case_levels, inputs, base, elasticity, log100, dummy_series, case.options
            )
            tables = debt_drivers(case_fit, specs, plugins, data, inputs, parts)
            for name, table in tables.items():
                outputs.write_drivers(case.name, name, table)
        _report_result(dataset, report)
        del dataset


DRIVERS = "drivers"
DEBT_TERMS = "debt_terms"
YEARLY_CONTRIBUTIONS = "yearly_contributions"
REFIT = "refit"
DRIVER_TABLES = (DRIVERS, DEBT_TERMS, YEARLY_CONTRIBUTIONS, REFIT)
"""VARだけの差が大きくなる理由の確かめの表の名前(7.6節「VARだけの差が大きくなる理由の確かめ」の1.〜3.。3.は年ごとの寄与と求め直した係数の2つ)。"""
POSTERIOR_MEAN = "posterior_mean"
FULL_PERIOD = "full"
BENCHMARK = "benchmark"
"""REFIT の case 列の値：事後平均、何も外さずに求め直した係数、会計上の関係に当たる目安。外した場合は時期の名前。"""
CHANGE = "change"
RESIDUAL = "residual"
"""DEBT_TERMS の行のうち、実際の変化と、項で説明できない残り(実際の変化 − 項の合計。推定の誤差の事後平均)。
ほかの行は要因。"""


def debt_drivers(
    fit: FittedModel,
    specs: Sequence[VariableSpec],
    plugins: Sequence[VariablePlugin],
    data: pd.DataFrame,
    inputs: projection.ProjectionInputs,
    parts: Mapping[str, xr.Dataset],
) -> dict[str, pd.DataFrame]:
    """VARだけで求めた債務残高の差が大きくなる理由の確かめ(7.6節)の4つの表。

    1. drivers：誤差を0にしたシナリオA・Bの経路の差を要因ごとに予測期間の終わりまで足し上げ、兆円に直す。
       経路は、この場合の予測と同じ1期ごとの処理を通したもの(parts。projection.decompose_scenarios の結果)。
       処置変数の行には、シナリオBでの上乗せ分の累計と1円あたりの値も入れる。
    2. debt_terms：推定期間の債務残高の式の項を、時期ごとに平均する。
    3. yearly_contributions・refit：産業向け政府支出の係数を、ほかの係数を事後平均に固定して求め直し、
       年ごとの寄与と、時期を外した係数を求める。

    Raises:
        ValueError: 産業向け政府支出の項が「係数の事後平均 × その期の値」になっていない場合(処置変数のラグを
            入れた場合など。求め直しの式が前提とする形でない)。
    """
    forms = {s.name: s.form for s in specs}
    a, b = (parts[sc] for sc in projection.SCENARIOS)
    contribution = (b["contribution"] - a["contribution"]).sel(variable=projection.DEBT).sum("period")
    contribution = contribution.to_series()
    last = {sc: float(parts[sc]["path"].sel(variable=projection.DEBT).isel(period=-1)) for sc in parts}
    form = forms[projection.DEBT]
    level_diff = float(
        projection.to_level(np.array(last[projection.SCENARIO_B]), form)
        - projection.to_level(np.array(last[projection.SCENARIO_A]), form)
    )
    yen = drivers.to_yen(contribution, level_diff)
    treatment_names = [s.name for s in specs if s.role is Role.TREATMENT]
    addon = inputs.treatments[projection.SCENARIO_B][treatment_names] - inputs.treatments[projection.SCENARIO_A][
        treatment_names
    ]
    addon_totals = {factor_name(FACTOR_TREATMENT, g): float(addon[g].sum()) for g in treatment_names}
    per = drivers.per_yen({f: float(yen[f]) for f in addon_totals}, addon_totals)
    breakdown = pd.DataFrame(
        {
            "factor": contribution.index,
            "contribution": contribution.to_numpy(),
            "yen": yen.to_numpy(),
            "addon_total": [addon_totals.get(f, np.nan) for f in contribution.index],
            "per_yen": [per.get(f, np.nan) for f in contribution.index],
        }
    )

    history = fit.history_terms(data)
    index = pd.PeriodIndex(history["period"].values, freq="Q")
    terms = history["term"].sel(variable=projection.DEBT).to_pandas()
    terms.index = index
    change = pd.Series(history["change"].sel(variable=projection.DEBT).to_numpy(), index=index)
    rows = terms.assign(**{RESIDUAL: change - terms.sum(axis=1), CHANGE: change})
    means = drivers.period_means(rows, DEBT_TERM_PERIODS)
    debt_terms = means.rename_axis("factor").reset_index()

    industry = _industry_spending(plugins)
    target = factor_name(FACTOR_TREATMENT, industry.name)
    x = pd.Series(history["treatment_value"].sel(treatment=industry.name).to_numpy(), index=index)
    summary = fit.coefficient_summary().set_index(["equation", "factor"])
    posterior_mean = float(summary.loc[(projection.DEBT, target), "mean"])
    if not np.allclose(terms[target].to_numpy(), posterior_mean * x.to_numpy()):
        raise ValueError(f"{target} の項が「係数の事後平均 × その期の値」になっていないため、係数を求め直せない")
    rest = drivers.remainder(change, terms, target)
    yearly = drivers.yearly_contributions(x, rest).rename_axis("year").reset_index()
    rows = [(POSTERIOR_MEAN, posterior_mean), (FULL_PERIOD, drivers.refit(x, rest))]
    rows += [(name, drivers.refit(x, rest, span)) for name, span in REFIT_EXCLUSIONS.items()]
    rows.append((BENCHMARK, drivers.benchmark(posterior_mean, float(per[target]))))
    refit = pd.DataFrame(rows, columns=["case", "coefficient"])
    return {DRIVERS: breakdown, DEBT_TERMS: debt_terms, YEARLY_CONTRIBUTIONS: yearly, REFIT: refit}


def _shares_record(shares: Mapping[Category, float]) -> dict[str, float]:
    return {category.value: float(value) for category, value in shares.items()}


def _industry_spending(plugins: Sequence[VariablePlugin]) -> VariableSpec:
    """補正予算の額を足す処置変数(入れ先が産業向け政府支出のもの)。"""
    found = [p.spec for p in plugins if getattr(p, "destination", None) is Destination.INDUSTRY_SPENDING]
    if len(found) != 1:
        raise ValueError("入れ先が産業向け政府支出の処置変数が、ちょうど1つでない")
    return found[0]


def _origin_history(
    fit: FittedModel, case_levels: pd.DataFrame, spec: VariableSpec, log100: Callable[[pd.Series], pd.Series]
) -> pd.DataFrame:
    """起点(2026Q2)の処置変数の値を、替えた水準にしてモデルに入れる形にした表(fit.with_history に渡す)。"""
    value = case_levels.loc[[projection.ORIGIN], spec.name]
    model_value = log100(value) if spec.form is Form.LOG100 else value
    return model_value.to_frame(spec.name)


def _report_result(dataset: xr.Dataset, report: Callable[[str], None]) -> None:
    """予測の終わりの、債務残高対GDP比の差(B − A)の中央値と90%区間を報告する(forecast と同じ形)。"""
    ratio = dataset["debt_to_gdp"].isel(period=-1)
    diff = (ratio.sel(scenario=projection.SCENARIO_B) - ratio.sel(scenario=projection.SCENARIO_A)).to_numpy()
    low, mid, high = pd.Series(diff).quantile(list(projection.QUANTILES))
    period = str(dataset["period"].to_numpy()[-1])
    report(f"  {period} の債務残高対GDP比の差(B − A)：中央値 {mid:.2f}ポイント(90%区間 {low:.2f}〜{high:.2f})")
