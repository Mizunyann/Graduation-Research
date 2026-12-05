"""scenarios 段階：予測期間の入力を作る(README 3章、Research-Spec.md 5章・7.6節)。

次のものを作って data/scenarios/ に書く。forecast はこれを読むだけで、自分では作らない。

- 外生変数3つの予測期間の値(両シナリオに共通。6.3節)。外生変数のプラグインの build_future が作る。
- 処置変数の予測期間の値の内訳(シナリオAの延長分と、シナリオBの上乗せ分。5章)。scenario_inputs が作る。
  本体は中心の割合と均等割りで作る。感度分析の場合の値は sensitivity が同じ scenario_inputs で作る。
- 税収弾性値 e0, e1 の推定とその確かめ、2025年度の T/Y(7.6節)。

税収弾性値の推定は次のとおり。

- 1996〜2025年度の年度のデータで、Δlog T_t = a + e0 Δlog Y_t + e1 Δlog Y_{t-1} + Σ δ_k ダミー_k,t + u_t を
  最小二乗法で推定する。Δlog は自然対数の差で、100倍はしない。
- e = e0 + e1 の標準誤差は、e0 と e1 の共分散を含めて求め、信頼区間は残差の自由度の t 分布でとる。
- 推定の後に足した確かめ(e の検定、影響の大きい年度、残差の自己相関、e1 = 0 とした推定、前後半に分けた推定)も
  ここで求める(7.6節の「推定の後に足した確かめ」)。本番に用いる e0, e1 は変えない。
- 最小二乗法の部品は実装が1つのため ports で宣言せず、main.py から関数として受け取る。結果の形(Regression)はここで定め、
  adapters の実装がここから import する。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from application import scenario_inputs
from application.ports import DataSource, ProjectedVariablePlugin, TreatmentVariablePlugin, VariablePlugin
from core.accounting import tax_hike_fiscal_years, tax_ratio
from core.timeline import (
    ELASTICITY_EXCLUDED_YEARS,
    ELASTICITY_HALVES,
    FORECAST,
    TAX_ELASTICITY_YEARS,
    TAX_RATIO_YEAR,
)
from core.variable_spec import Role

TAX_SOURCE, TAX_KEY, TAX_COLUMN = "mof_tax", "zeisyu", "一般会計税収"
"""国の一般会計税収(億円、年度)。"""

GDP_SOURCE, GDP_KEY, GDP_COLUMN = "esri_qe", "gaku-mfy", "GDP"
"""名目GDPの年度の値(10億円)。"""

TAX_TO_TRILLION = 1e-4
"""一般会計税収の単位(億円)を兆円にする倍率。"""

GDP_TO_TRILLION = 1e-3
"""名目GDPの年度の値の単位(10億円)を兆円にする倍率。"""

CONSTANT = "const"
SAME_YEAR = "e0"
NEXT_YEAR = "e1"
"""説明変数(係数)の名前。e0 は同じ年度の名目GDPの伸び、e1 は前の年度の名目GDPの伸びの係数。
ダミー変数は core.accounting.tax_hike_fiscal_years の名前を用いる。"""

BREUSCH_GODFREY_LAGS = (1, 2)
"""残差の自己相関を確かめる Breusch–Godfrey 検定のラグ(7.6節の「推定の後に足した確かめ」の3.)。"""

TESTED_E = {"zero": 0.0, "one": 1.0}
"""e の t 検定で確かめる値(同じく1.)。1.0 は感度分析で比べる値。"""


@dataclass(frozen=True)
class Regression:
    """最小二乗法の結果(税収弾性値の推定。Research-Spec.md 7.6節)。

    標準誤差は、誤差の分散が一定であるとした通常の最小二乗法のもの。

    Attributes:
        coefficients: 説明変数ごとの行。列は coef(係数)・se(標準誤差)・t(t 値)・p(両側の p 値)。
        covariance: 係数の推定値の共分散行列。行と列は説明変数(coefficients の行と同じ順)。
        nobs: 観測数。
        df_resid: 残差の自由度(観測数 − 係数の数)。
        r_squared: 決定係数(定数があるときは平均からの偏差で測るもの)。
        residuals: 残差。索引は被説明変数と同じ。
    """

    coefficients: pd.DataFrame
    covariance: pd.DataFrame
    nobs: int
    df_resid: int
    r_squared: float
    residuals: pd.Series


@dataclass(frozen=True)
class TaxElasticity:
    """税収弾性値の推定の結果と、2025年度の T/Y(7.6節)。

    Attributes:
        first_year, last_year: 推定に用いた年度の最初と最後。
        e0, e1: 同じ年度に入る分と、翌年度に遅れて入る分。
        e: 税収弾性値 e0 + e1。
        se_e: e の標準誤差(e0 と e1 の共分散を含める)。
        interval: 信頼区間の幅(例：0.95)。
        e_low, e_high: e の信頼区間の両端。
        regression: 最小二乗法の結果(全係数の表、共分散、観測数、自由度、決定係数)。
        tax_to_gdp_year: T/Y に用いた年度。
        tax_to_gdp: T/Y(比)。
    """

    first_year: int
    last_year: int
    e0: float
    e1: float
    e: float
    se_e: float
    interval: float
    e_low: float
    e_high: float
    regression: Regression
    tax_to_gdp_year: int
    tax_to_gdp: float

    def to_record(self) -> dict:
        """JSON に書く形。全係数の表は、説明変数の名前ごとに coef・se・t・p を持つ。"""
        r = self.regression
        return {
            "first_year": self.first_year,
            "last_year": self.last_year,
            "e0": self.e0,
            "e1": self.e1,
            "e": self.e,
            "se_e": self.se_e,
            "interval": self.interval,
            "e_low": self.e_low,
            "e_high": self.e_high,
            "nobs": r.nobs,
            "df_resid": r.df_resid,
            "r_squared": r.r_squared,
            "coefficients": {
                name: {key: float(value) for key, value in row.items()}
                for name, row in r.coefficients.iterrows()
            },
            "tax_to_gdp_year": self.tax_to_gdp_year,
            "tax_to_gdp": self.tax_to_gdp,
        }


@dataclass(frozen=True)
class ElasticityChecks:
    """税収弾性値の推定の後に足した確かめ(7.6節の「推定の後に足した確かめ」の1.〜5.)。

    推定し直した回は、消費税率の引き上げダミーが0だけになったら、そのダミーを除いてある。

    Attributes:
        tests_e: e = 値 の t 検定(制約が1つの Wald 検定、両側)。TESTED_E の名前ごとに (t 値, p 値)。
        corr_e0_e1: e0 と e1 の推定値どうしの相関。
        leave_one_out: 1年度ずつ除いて推定し直した結果。除いた年度ごと。
        excluded: ELASTICITY_EXCLUDED_YEARS の年度を除いて推定し直した結果。(除いた年度, 結果) の順。
        durbin_watson: 残差の Durbin–Watson 統計量。
        breusch_godfrey: Breusch–Godfrey 検定。BREUSCH_GODFREY_LAGS のラグごとに (LM 統計量, p 値)。
        without_e1: 前の年度の名目GDPの伸びを除いて推定した結果。
        halves: ELASTICITY_HALVES の期間ごとに推定した結果。(期間の年度, 結果) の順。
    """

    tests_e: Mapping[str, tuple[float, float]]
    corr_e0_e1: float
    leave_one_out: Mapping[int, Regression]
    excluded: tuple[tuple[tuple[int, ...], Regression], ...]
    durbin_watson: float
    breusch_godfrey: Mapping[int, tuple[float, float]]
    without_e1: Regression
    halves: tuple[tuple[range, Regression], ...]

    def to_record(self) -> dict:
        """JSON に書く形。推定し直した結果は、観測数・残差の自由度と、e0・e1 の coef・se・t・p だけを書く。"""
        return {
            "test_e": {name: {"t": t, "p": p} for name, (t, p) in self.tests_e.items()},
            "corr_e0_e1": self.corr_e0_e1,
            "leave_one_out": {str(fy): _refit_record(r) for fy, r in self.leave_one_out.items()},
            "excluded": [{"years": list(years), **_refit_record(r)} for years, r in self.excluded],
            "autocorrelation": {
                "durbin_watson": self.durbin_watson,
                "breusch_godfrey": [
                    {"lags": lags, "lm": lm, "p": p} for lags, (lm, p) in self.breusch_godfrey.items()
                ],
            },
            "without_e1": _refit_record(self.without_e1),
            "halves": [
                {"first_year": years[0], "last_year": years[-1], **_refit_record(r)} for years, r in self.halves
            ],
        }


def elasticity_design(tax: pd.Series, gdp: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """推定の式の被説明変数と説明変数(推定する年度の分)。

    Args:
        tax: 国の一般会計税収。年度の PeriodIndex(freq="Y")。単位は問わない(伸び率だけを用いる)。
        gdp: 名目GDPの年度の値。年度の PeriodIndex(freq="Y")。

    Returns:
        (Δlog T, 説明変数の表)。索引は年度(int)で、TAX_ELASTICITY_YEARS の30年度。説明変数の列は
        定数、e0、e1、消費税率の引き上げダミー(引き上げの年度に1)。

    Raises:
        ValueError: 要る年度(税収は1年度前から、名目GDPは2年度前から)が欠けている、値が正でない場合。
    """
    years = list(TAX_ELASTICITY_YEARS)
    log_tax = np.log(_years(tax, range(years[0] - 1, years[-1] + 1), "一般会計税収"))
    log_gdp = np.log(_years(gdp, range(years[0] - 2, years[-1] + 1), "名目GDP"))
    growth_tax = log_tax.diff()
    growth_gdp = log_gdp.diff()
    x = pd.DataFrame(
        {
            CONSTANT: 1.0,
            SAME_YEAR: growth_gdp.loc[years].to_numpy(),
            NEXT_YEAR: growth_gdp.shift(1).loc[years].to_numpy(),
        },
        index=pd.Index(years, name="fiscal_year"),
    )
    for name, hike_years in tax_hike_fiscal_years().items():
        x[name] = [1.0 if fy in hike_years else 0.0 for fy in years]
    y = pd.Series(growth_tax.loc[years].to_numpy(), index=x.index, name="dlog_tax")
    return y, x


def estimate_tax_elasticity(
    tax: pd.Series,
    gdp: pd.Series,
    ols: Callable[[pd.Series, pd.DataFrame], Regression],
    interval: float,
) -> TaxElasticity:
    """税収弾性値 e0, e1 を推定し、e の信頼区間と2025年度の T/Y を求める(7.6節)。

    Args:
        tax: 国の一般会計税収(億円)。年度の PeriodIndex(freq="Y")。
        gdp: 名目GDPの年度の値(10億円)。年度の PeriodIndex(freq="Y")。
        ols: 最小二乗法(通常の標準誤差)。
        interval: e の信頼区間の幅(run.toml の [sensitivity.tax_elasticity] の interval)。
    """
    if not 0 < interval < 1:
        raise ValueError(f"信頼区間の幅は0〜1の間とする：{interval}")
    y, x = elasticity_design(tax, gdp)
    regression = ols(y, x)
    coef = regression.coefficients["coef"]
    cov = regression.covariance
    e0, e1 = float(coef[SAME_YEAR]), float(coef[NEXT_YEAR])
    se_e = _se_of_sum(cov)
    half = float(stats.t.ppf((1 + interval) / 2, regression.df_resid)) * se_e
    ratio_tax = _years(tax, [TAX_RATIO_YEAR], "一般会計税収").iloc[0] * TAX_TO_TRILLION
    ratio_gdp = _years(gdp, [TAX_RATIO_YEAR], "名目GDP").iloc[0] * GDP_TO_TRILLION
    return TaxElasticity(
        first_year=int(y.index[0]),
        last_year=int(y.index[-1]),
        e0=e0,
        e1=e1,
        e=e0 + e1,
        se_e=se_e,
        interval=interval,
        e_low=e0 + e1 - half,
        e_high=e0 + e1 + half,
        regression=regression,
        tax_to_gdp_year=TAX_RATIO_YEAR,
        tax_to_gdp=tax_ratio(ratio_tax, ratio_gdp),
    )


def check_tax_elasticity(
    tax: pd.Series,
    gdp: pd.Series,
    ols: Callable[[pd.Series, pd.DataFrame], Regression],
) -> ElasticityChecks:
    """推定の後に足した確かめを求める(7.6節の「推定の後に足した確かめ」)。引数は estimate_tax_elasticity と同じ。

    - Durbin–Watson 統計量は、残差の差の2乗和 ÷ 残差の2乗和。
    - Breusch–Godfrey 検定は、残差を本番の説明変数とラグの残差(最初の期は0で埋める)に回帰し、
      LM = 観測数 × 決定係数 を自由度(ラグの数)のカイ二乗分布で見る(statsmodels の acorr_breusch_godfrey と同じ)。
    """
    y, x = elasticity_design(tax, gdp)
    base = ols(y, x)
    coef, cov = base.coefficients["coef"], base.covariance
    e, se_e = float(coef[SAME_YEAR] + coef[NEXT_YEAR]), _se_of_sum(cov)
    tests_e = {}
    for name, value in TESTED_E.items():
        t = (e - value) / se_e
        tests_e[name] = (float(t), float(2 * stats.t.sf(abs(t), base.df_resid)))
    corr = cov.loc[SAME_YEAR, NEXT_YEAR] / np.sqrt(cov.loc[SAME_YEAR, SAME_YEAR] * cov.loc[NEXT_YEAR, NEXT_YEAR])
    residuals = base.residuals.to_numpy()
    durbin_watson = float(np.sum(np.diff(residuals) ** 2) / np.sum(residuals**2))
    breusch_godfrey = {}
    for lags in BREUSCH_GODFREY_LAGS:
        lagged = pd.DataFrame(
            {f"residual_lag{j}": base.residuals.shift(j, fill_value=0.0) for j in range(1, lags + 1)}
        )
        aux = ols(base.residuals, pd.concat([x, lagged], axis=1))
        lm = aux.nobs * aux.r_squared
        breusch_godfrey[lags] = (float(lm), float(stats.chi2.sf(lm, lags)))
    years = y.index
    return ElasticityChecks(
        tests_e=tests_e,
        corr_e0_e1=float(corr),
        leave_one_out={int(fy): _refit(y, x, years != fy, ols) for fy in years},
        excluded=tuple((tuple(drop), _refit(y, x, ~years.isin(drop), ols)) for drop in ELASTICITY_EXCLUDED_YEARS),
        durbin_watson=durbin_watson,
        breusch_godfrey=breusch_godfrey,
        without_e1=_refit(y, x.drop(columns=NEXT_YEAR), np.ones(len(y), dtype=bool), ols),
        halves=tuple((half, _refit(y, x, years.isin(half), ols)) for half in ELASTICITY_HALVES),
    )


@dataclass(frozen=True)
class Outputs:
    """scenarios が書くもの(data/scenarios/)。

    Attributes:
        write_exogenous: 外生変数の予測期間の値(行は四半期、列は変数)。
        write_treatment: 処置変数の値の内訳(treatment_table の形)。
        write_addon_annual: 上乗せ分の年度ごとの額(TreatmentInputs.addon_annual)。
        write_elasticity: 税収弾性値(TaxElasticity.to_record に checks を足したもの)。
    """

    write_exogenous: Callable[[pd.DataFrame], None]
    write_treatment: Callable[[pd.DataFrame], None]
    write_addon_annual: Callable[[pd.DataFrame], None]
    write_elasticity: Callable[[Mapping], None]


def exogenous_future(
    plugins: Sequence[VariablePlugin], levels: pd.DataFrame, sources: Mapping[str, DataSource]
) -> pd.DataFrame:
    """外生変数の予測期間(2026Q3〜2032Q1)の値を、プラグインの build_future で作る(両シナリオに共通)。"""
    columns = {}
    for plugin in plugins:
        if plugin.spec.role is not Role.EXOGENOUS:
            continue
        if not isinstance(plugin, ProjectedVariablePlugin):
            raise TypeError(f"{plugin.spec.name}: 外生変数のプラグインが ProjectedVariablePlugin でない")
        name = plugin.spec.name
        future = plugin.build_future(levels[name], {n: sources[n] for n in plugin.sources}, FORECAST)
        if not future.index.equals(FORECAST) or future.isna().any():
            raise ValueError(f"{name}: 予測期間({FORECAST[0]}〜{FORECAST[-1]})の値がそろっていない")
        columns[name] = future
    return pd.DataFrame(columns, index=FORECAST)


def treatment_plugins(plugins: Sequence[VariablePlugin]) -> list[TreatmentVariablePlugin]:
    """処置変数のプラグイン(登録の順)。"""
    treatments = [p for p in plugins if p.spec.role is Role.TREATMENT]
    for plugin in treatments:
        if not isinstance(plugin, TreatmentVariablePlugin):
            raise TypeError(f"{plugin.spec.name}: 処置変数のプラグインが TreatmentVariablePlugin でない")
    return treatments


def treatment_table(inputs: scenario_inputs.TreatmentInputs) -> pd.DataFrame:
    """処置変数の値の内訳を、行が (四半期, 変数)、列が延長分(extension)と上乗せ分(addon)の表にする。

    合計は持たない。シナリオAは延長分、シナリオBは延長分＋上乗せ分として求める。
    """
    frames = [
        pd.DataFrame({"extension": path.extension, "addon": path.addon}).assign(variable=name)
        for name, path in inputs.paths.items()
    ]
    table = pd.concat(frames).rename_axis("quarter").set_index("variable", append=True)
    return table.sort_index(level="quarter", sort_remaining=False, kind="stable")


def run(
    plugins: Sequence[VariablePlugin],
    levels: pd.DataFrame,
    sources: Mapping[str, DataSource],
    ols: Callable[[pd.Series, pd.DataFrame], Regression],
    interval: float,
    outputs: Outputs,
    report: Callable[[str], None] = lambda message: None,
) -> TaxElasticity:
    """シナリオA・Bの入力と税収弾性値を作って書く。

    Args:
        plugins: 登録したすべての変数のプラグイン。外生変数と処置変数のものを使う。
        levels: 季節調整をかけた後の、元の水準の過去の系列(data/processed/levels.csv)。
        sources: 取得先の名前から DataSource への対応。プラグインの取得先と、ここ・scenario_inputs で読む
            取得先をすべて含む。
        ols: 最小二乗法(通常の標準誤差)。
        interval: e の信頼区間の幅(run.toml の [sensitivity.tax_elasticity] の interval)。
        outputs: 書き出す先。
    """
    exogenous = exogenous_future(plugins, levels, sources)
    growth = scenario_inputs.outlook_growth(sources)
    treatment = scenario_inputs.treatment_paths(
        treatment_plugins(plugins),
        levels,
        sources,
        growth,
        scenario_inputs.roadmap_items(sources),
        scenario_inputs.existing_frameworks(sources),
    )
    tax = sources[TAX_SOURCE].load(TAX_KEY)[TAX_COLUMN]
    gdp = sources[GDP_SOURCE].load(GDP_KEY)[GDP_COLUMN]
    result = estimate_tax_elasticity(tax, gdp, ols, interval)
    checks = check_tax_elasticity(tax, gdp, ols)

    outputs.write_exogenous(exogenous)
    outputs.write_treatment(treatment_table(treatment))
    outputs.write_addon_annual(treatment.addon_annual)
    outputs.write_elasticity({**result.to_record(), "checks": checks.to_record()})

    used = treatment.addon_annual.index
    rates = "、".join(f"{fy}年度 {growth[fy]:.2f}%" for fy in used)
    report(f"シナリオAの伸び率 g_t：{rates}")
    for fy, row in treatment.addon_annual.iterrows():
        parts = " ＋ ".join(f"{name} {value:.2f}" for name, value in row.items())
        report(f"シナリオBの上乗せ分({fy}年度、兆円)：{parts} ＝ {row.sum():.2f}")
    report(
        f"税収弾性値：e0 = {result.e0:.3f}、e1 = {result.e1:.3f}、e = {result.e:.3f}"
        f"({interval:.0%}信頼区間 {result.e_low:.3f}〜{result.e_high:.3f})、"
        f"{result.tax_to_gdp_year}年度の T/Y = {result.tax_to_gdp:.4f}"
    )
    return result


def _years(series: pd.Series, years, name: str) -> pd.Series:
    """年度の系列から、指定した年度の値を取り出す(索引は年度の int)。欠けや正でない値があれば止める。"""
    index = series.index
    if not isinstance(index, pd.PeriodIndex) or index.freqstr not in ("Y", "Y-DEC"):
        raise ValueError(f"{name}：年度の PeriodIndex(freq=\"Y\")の系列に限る")
    by_year = pd.Series(series.to_numpy(dtype=float), index=index.year)
    wanted = list(years)
    missing = [fy for fy in wanted if fy not in by_year.index or pd.isna(by_year.get(fy))]
    if missing:
        raise ValueError(f"{name}：要る年度がない({missing})")
    values = by_year.loc[wanted]
    if (values <= 0).any():
        raise ValueError(f"{name}：正でない値がある({list(values.index[values <= 0])})")
    return values


def _se_of_sum(cov: pd.DataFrame) -> float:
    """e = e0 + e1 の標準誤差。e0 と e1 は同じ回帰で推定するため、共分散を含める。"""
    variance = cov.loc[SAME_YEAR, SAME_YEAR] + cov.loc[NEXT_YEAR, NEXT_YEAR] + 2 * cov.loc[SAME_YEAR, NEXT_YEAR]
    return float(np.sqrt(variance))


def _refit(y: pd.Series, x: pd.DataFrame, keep, ols: Callable[[pd.Series, pd.DataFrame], Regression]) -> Regression:
    """keep が真の年度だけで推定し直す。0だけになった列(消費税率の引き上げダミー)は除く。"""
    xs = x[keep]
    return ols(y[keep], xs.loc[:, (xs != 0).any()])


def _refit_record(regression: Regression) -> dict:
    """推定し直した結果の JSON の形。e0・e1 は推定に含めたものだけを書く。"""
    rows = regression.coefficients
    return {
        "nobs": regression.nobs,
        "df_resid": regression.df_resid,
        **{
            name: {key: float(value) for key, value in rows.loc[name].items()}
            for name in (SAME_YEAR, NEXT_YEAR)
            if name in rows.index
        },
    }
