"""Bayesian VAR(Research-Spec.md 7章)。PyMC でモデルを書き、nutpie の NUTS で推定する。

遠いラグの縮め方(A_i は λ/i、B_i と C_i は λ/(i+1))は値ではなく式の形であるため、ここに書く。
固定するハイパーパラメータの値(q_z, q_d, 100σ_j, 2σ_j, η)は core/hyperparams.py に置く。

ダミー変数の列は、推定の前に次の2つを行う(Research-Spec.md 6.3節「推定に用いるダミー変数の列」)。
- 推定の期間の中ですべて0の列(まだ起きていない出来事など)は外す。本番(全期間)では、どの列も外れない。
- 値がまったく同じ列(駆け込みダミーのラグ1と引き上げダミーのラグ0など)は、先に出てくる
  ラグの小さい方だけを残す。2つの係数はデータからは和しか決まらないため。
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr

from adapters.models.common import future_index
from application.ports import (
    FACTOR_CONSTANT,
    FACTOR_DUMMIES,
    FACTOR_EXOGENOUS,
    FACTOR_LAGS,
    FACTOR_OWN_LAGS,
    FACTOR_STEP_HOOK,
    FACTOR_TREATMENT,
    Diagnostics,
    FittedModel,
    Forecaster,
    StepHook,
    factor_name,
)
from core.hyperparams import (
    DUMMY_LAG,
    ERROR_SCALE_PRIOR_SCALE,
    EXOGENOUS_LAG,
    LKJ_ETA,
    WIDE_PRIOR_SCALE,
    Hyperparams,
)
from core.period import QUARTER_FREQ
from core.variable_spec import Role, VariableSpec


class Block(Enum):
    """説明変数の列が、7.1.1節の式のどの項に入るか。"""

    CONSTANT = "c"
    ENDOGENOUS = "A"
    TREATMENT = "B"
    EXOGENOUS = "C"
    DUMMY = "D"


@dataclass(frozen=True)
class Column:
    """説明変数の1列。variable の lag 期前の値。定数項は variable を空、lag を0とする。"""

    block: Block
    variable: str
    lag: int

    @property
    def label(self) -> str:
        return "const" if self.block is Block.CONSTANT else f"{self.variable}@{self.lag}"


@dataclass(frozen=True)
class Roles:
    """specs を役割で分けた変数の名前。それぞれ specs の順に並べる。"""

    endogenous: tuple[str, ...]
    treatment: tuple[str, ...]
    exogenous: tuple[str, ...]  # ダミー変数以外
    dummies: tuple[str, ...]

    @classmethod
    def from_specs(cls, specs: Sequence[VariableSpec]) -> "Roles":
        def names(role: Role, dummy: bool) -> tuple[str, ...]:
            return tuple(s.name for s in specs if s.role is role and s.is_dummy == dummy)

        roles = cls(
            endogenous=names(Role.ENDOGENOUS, False),
            treatment=names(Role.TREATMENT, False),
            exogenous=names(Role.EXOGENOUS, False),
            dummies=names(Role.EXOGENOUS, True),
        )
        if not roles.endogenous:
            raise ValueError("内生変数がない")
        return roles

    @property
    def scaled(self) -> tuple[str, ...]:
        """尺度 σ_j を計算し、中心化する変数(ダミー変数以外のすべて。7.3.1)。"""
        return self.endogenous + self.treatment + self.exogenous


@dataclass(frozen=True)
class Design:
    """推定に用いる行列(7.1.1節の式を、係数について線形の回帰の形に並べたもの)。

    Attributes:
        y: 被説明変数(T×k)。中心化した内生変数。
        x: 説明変数(T×K)。列の並びは columns。
        index: y の行の四半期。最初の max_lag 期はラグを作るためだけに使い、ここに入らない。
        endogenous: y の列の並び(内生変数の名前)。
        columns: x の列。定数項、A_1..A_p、B_0..B_qg、C_0..C_qz、D_0..D_qd の順。
        dropped: 推定の期間の中ですべて0のため外したダミー変数の列。
        merged: 値が同じため外したダミー変数の列と、代わりに残した列の組 (外した列, 残した列)。
        max_lag: 最初に捨てた期の数。
    """

    y: np.ndarray
    x: np.ndarray
    index: pd.PeriodIndex
    endogenous: tuple[str, ...]
    columns: tuple[Column, ...]
    dropped: tuple[Column, ...]
    merged: tuple[tuple[Column, Column], ...]
    max_lag: int


# ---------------------------------------------------------------------------
# 推定の前の準備(7.3.1)と、行列・事前分布の組み立て(MCMC を回さずにテストできる部分)
# ---------------------------------------------------------------------------


def max_lag(hyperparams: Hyperparams) -> int:
    """ラグを作るために、推定の期間の最初から捨てる期の数。"""
    return max(hyperparams.p, hyperparams.q_g, EXOGENOUS_LAG, DUMMY_LAG)


def _lagged(data: pd.DataFrame, name: str, lag: int, start: int) -> np.ndarray:
    """data[name] の lag 期前の値を、start 行目以降の行について返す。"""
    values = data[name].to_numpy(dtype=float)
    return values[start - lag : len(values) - lag]


@dataclass(frozen=True)
class _DummyColumns:
    kept: list[Column]
    values: list[np.ndarray]
    dropped: list[Column]
    merged: list[tuple[Column, Column]]


def _dummy_columns(data: pd.DataFrame, dummies: Sequence[str], start: int) -> _DummyColumns:
    """ダミー変数のラグ0〜q_d の列を、ラグの小さい順に並べる(start 行目以降の行)。

    すべて0の列は外す。それまでに残した列と値がまったく同じ列は外し、残した列と組にして記録する。
    """
    result = _DummyColumns([], [], [], [])
    for lag in range(DUMMY_LAG + 1):
        for name in dummies:
            column = Column(Block.DUMMY, name, lag)
            v = _lagged(data, name, lag, start)
            if not np.any(v != 0):
                result.dropped.append(column)
                continue
            same = next(
                (k for k, w in zip(result.kept, result.values) if np.array_equal(v, w)), None
            )
            if same is not None:
                result.merged.append((column, same))
                continue
            result.kept.append(column)
            result.values.append(v)
    return result


def ar_scale(data: pd.DataFrame, name: str, p: int, dummies: Sequence[str]) -> float:
    """尺度 σ_j(7.3.1)。

    定数項、自分のラグ1〜p、ダミー変数(ラグ0〜q_d)を説明変数とする AR(p) を最小二乗法で当てはめ、
    残差の標準偏差(残差平方和 ÷ (データ数 − 説明変数の数) の平方根)を返す。
    最初の max(p, q_d) 期はラグを作るためだけに使う。ダミー変数の列は、VAR と同じく、すべて0の列を
    外し、値が同じ列は1つにまとめる。
    """
    start = max(p, DUMMY_LAG)
    n = len(data) - start
    dummy = _dummy_columns(data, dummies, start)
    x = np.column_stack(
        [np.ones(n)] + [_lagged(data, name, i, start) for i in range(1, p + 1)] + dummy.values
    )
    y = _lagged(data, name, 0, start)
    if n <= x.shape[1]:
        raise ValueError(f"{name}: データ数({n})が説明変数の数({x.shape[1]})以下")
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    return float(np.sqrt(resid @ resid / (n - x.shape[1])))


def design(data: pd.DataFrame, roles: Roles, hyperparams: Hyperparams) -> Design:
    """被説明変数と説明変数の行列を作る。data は中心化した後のもの。"""
    start = max_lag(hyperparams)
    if len(data) - start <= 0:
        raise ValueError("推定の期間がラグの次数より短い")
    columns = [Column(Block.CONSTANT, "", 0)]
    values = [np.ones(len(data) - start)]

    def add(block: Block, names: Sequence[str], lags: range) -> None:
        for lag in lags:
            for name in names:
                columns.append(Column(block, name, lag))
                values.append(_lagged(data, name, lag, start))

    add(Block.ENDOGENOUS, roles.endogenous, range(1, hyperparams.p + 1))
    add(Block.TREATMENT, roles.treatment, range(hyperparams.q_g + 1))
    add(Block.EXOGENOUS, roles.exogenous, range(EXOGENOUS_LAG + 1))
    dummy = _dummy_columns(data, roles.dummies, start)
    columns += dummy.kept
    values += dummy.values

    y = np.column_stack([_lagged(data, name, 0, start) for name in roles.endogenous])
    return Design(
        y=y,
        x=np.column_stack(values),
        index=data.index[start:],
        endogenous=roles.endogenous,
        columns=tuple(columns),
        dropped=tuple(dummy.dropped),
        merged=tuple(dummy.merged),
        max_lag=start,
    )


def prior(
    design: Design, sigma: Mapping[str, float], hyperparams: Hyperparams
) -> tuple[np.ndarray, np.ndarray]:
    """係数の事前分布の平均と標準偏差(どちらも K×k。行が説明変数の列、列が内生変数の式)。

    - 定数項・D_i：平均0、標準偏差 100σ_j(7.3.4)
    - A_i：自分の1期前だけ平均1、ほかは0。標準偏差は自分のラグ λ/i、他の変数のラグ θλ/i·σ_j/σ_l(7.3.2)
    - B_i・C_i：平均0、標準偏差 λ/(i+1)·σ_j/σ_l(7.3.3)
    """
    lam, theta = hyperparams.lam, hyperparams.theta
    mean = np.zeros((len(design.columns), len(design.endogenous)))
    sd = np.zeros_like(mean)
    for r, column in enumerate(design.columns):
        for c, j in enumerate(design.endogenous):
            match column.block:
                case Block.CONSTANT | Block.DUMMY:
                    sd[r, c] = WIDE_PRIOR_SCALE * sigma[j]
                case Block.ENDOGENOUS if column.variable == j:
                    mean[r, c] = 1.0 if column.lag == 1 else 0.0
                    sd[r, c] = lam / column.lag
                case Block.ENDOGENOUS:
                    sd[r, c] = theta * lam / column.lag * sigma[j] / sigma[column.variable]
                case Block.TREATMENT | Block.EXOGENOUS:
                    sd[r, c] = lam / (column.lag + 1) * sigma[j] / sigma[column.variable]
    return mean, sd


def build_model(
    design: Design, prior_mean: np.ndarray, prior_sd: np.ndarray, sigma: Mapping[str, float]
) -> pm.Model:
    """PyMC のモデル(7.2節、7.3節)。

    係数は「事前分布の平均 ＋ 標準偏差 × 標準正規」の形(非中心化)で書く。分布は同じで、
    事前分布の幅が係数ごとに大きく違っても NUTS が動きやすくなる。
    Σ は誤差の大きさ τ_j(半正規分布(2σ_j))と相関行列 Ω(LKJ(η=2))に分ける(7.3.5)。
    """
    coords = {
        "column": [c.label for c in design.columns],
        "equation": list(design.endogenous),
        "period": [str(q) for q in design.index],
    }
    tau_scale = ERROR_SCALE_PRIOR_SCALE * np.array([sigma[j] for j in design.endogenous])
    with pm.Model(coords=coords) as model:
        z = pm.Normal("z", 0.0, 1.0, dims=("column", "equation"))
        coef = pm.Deterministic("coef", prior_mean + prior_sd * z, dims=("column", "equation"))
        chol, _, _ = pm.LKJCholeskyCov(
            "chol",
            n=len(design.endogenous),
            eta=LKJ_ETA,
            sd_dist=pm.HalfNormal.dist(sigma=tau_scale, shape=len(design.endogenous)),
            compute_corr=True,
        )
        pm.MvNormal(
            "y",
            mu=pm.math.dot(design.x, coef),
            chol=chol,
            observed=design.y,
            dims=("period", "equation"),
        )
    return model


# ---------------------------------------------------------------------------
# 予測の手法の実装
# ---------------------------------------------------------------------------


class BayesianVARFit(FittedModel):
    """推定を終えた Bayesian VAR。

    Attributes:
        idata: MCMC の結果(PyMC の pm.sample の戻り値)。
        design: 推定に用いた行列。外したダミー変数の列も記録する。
        means: 中心化で引いた平均(変数 → 値)。
        sigma: 尺度 σ_j(変数 → 値)。
        history: 推定に用いたデータ(中心化の前)の最後の max_lag 期。予測の最初のラグに用いる。
        future_seed: 将来の誤差の種(7.4.4節)。
    """

    def __init__(
        self,
        idata,
        design: Design,
        means: Mapping[str, float],
        sigma: Mapping[str, float],
        history: pd.DataFrame,
        future_seed: int,
    ) -> None:
        self.idata = idata
        self.design = design
        self.means = dict(means)
        self.sigma = dict(sigma)
        self.history = history
        self.future_seed = future_seed

    def simulate(
        self,
        futures: Mapping[str, pd.DataFrame],
        step_hook: StepHook | None = None,
    ) -> Mapping[str, xr.DataArray]:
        """未来の内生変数の経路を、パラメータの組ごとに1本ずつ作る(7.4.4節)。

        パラメータの組は、すべてのチェーンの組を並べたもの(組 s はチェーン c の d 番目、
        s = c × draws + d)。組 s の誤差は default_rng([将来の誤差の種, s]) から作る。
        誤差は期の順に作るため、予測する期の数を変えても、同じ期の誤差は変わらない。

        予測の期間で、推定のときに外したダミー変数の列(すべて0の列)に0以外が入るか、
        まとめた列の値が残した列と食い違えば、エラーにする。その列の係数は推定していないため。
        """
        if not futures:
            raise ValueError("futures が空")
        index = future_index(futures, self.history.index)
        tables = {name: self._regressors(future) for name, future in futures.items()}
        for name, table in tables.items():
            self._check_dummies(name, table)

        coef, chol = self._draws()
        n_draws, horizon = coef.shape[0], len(index)
        errors = self._errors(chol, horizon)

        endogenous = list(self.design.endogenous)
        endo_means = np.array([self.means[j] for j in endogenous])
        endo_rows, endo_lags = self._endogenous_rows()
        # 内生変数のラグ以外の項(定数項・処置変数・外生変数・ダミー変数)。どの組も同じ x に係数を掛ける
        fixed_rows = [r for r, c in enumerate(self.design.columns) if c.block is not Block.ENDOGENOUS]
        fixed = {
            name: np.einsum(
                "hK,sKk->shk", self._fixed_x(table, horizon, fixed_rows), coef[:, fixed_rows, :]
            )
            for name, table in tables.items()
        }
        # 推定の期間の最後の値(中心化した内生変数)。予測の最初の期のラグに使う
        last = self.history[endogenous].to_numpy(dtype=float) - endo_means

        paths = {name: np.empty((n_draws, horizon, len(endogenous))) for name in futures}
        for step in range(horizon):
            for name, path in paths.items():
                mu = fixed[name][:, step, :] + errors[:, step, :]
                for row, lag in zip(endo_rows, endo_lags):
                    # row は内生変数ごとの行の番号(定義の順)。ラグ lag 期前の値に係数を掛ける
                    if step - lag >= 0:
                        x = path[:, step - lag, :] - endo_means
                    else:
                        x = np.broadcast_to(last[len(last) + step - lag], (n_draws, len(endogenous)))
                    mu += np.einsum("sl,slk->sk", x, coef[:, row, :])
                path[:, step, :] = mu + endo_means
            if step_hook is not None:
                step_hook(step, paths)

        coords = {
            "draw": np.arange(n_draws),
            "period": [str(q) for q in index],
            "variable": endogenous,
        }
        return {
            name: xr.DataArray(path, coords=coords, dims=("draw", "period", "variable"))
            for name, path in paths.items()
        }

    # --- simulate の部品 ---

    def _regressors(self, future: pd.DataFrame) -> pd.DataFrame:
        """推定の最後の max_lag 期と予測の期間をつなぎ、内生変数以外の列を中心化した表。"""
        names = [
            c.variable
            for c in self.design.columns + self.design.dropped
            if c.block in (Block.TREATMENT, Block.EXOGENOUS, Block.DUMMY)
        ]
        names = list(dict.fromkeys(names + [a.variable for pair in self.design.merged for a in pair]))
        missing = set(names) - set(future.columns)
        if missing:
            raise ValueError(f"futures に列がない: {sorted(missing)}")
        if future[names].isna().any().any():
            raise ValueError("futures に欠けた値がある")
        table = pd.concat([self.history[names], future[names]]).astype(float)
        for name in names:
            if name in self.means:  # ダミー変数は中心化しない
                table[name] = table[name] - self.means[name]
        return table

    def _value(self, table: pd.DataFrame, column: Column, step: int) -> float:
        """予測の step 期目(0 始まり)における column の値。"""
        if column.block is Block.CONSTANT:
            return 1.0
        return float(table[column.variable].iloc[self.design.max_lag + step - column.lag])

    def _check_dummies(self, scenario: str, table: pd.DataFrame) -> None:
        horizon = len(table) - self.design.max_lag
        for step in range(horizon):
            for column in self.design.dropped:
                if self._value(table, column, step) != 0:
                    raise ValueError(
                        f"{scenario}: 推定の期間ですべて0のため外した列 {column.label} が、"
                        f"予測の{step + 1}期目に0でない"
                    )
            for removed, kept in self.design.merged:
                if self._value(table, removed, step) != self._value(table, kept, step):
                    raise ValueError(
                        f"{scenario}: {kept.label} にまとめた列 {removed.label} の値が、"
                        f"予測の{step + 1}期目に {kept.label} と食い違う"
                    )

    def _fixed_x(self, table: pd.DataFrame, horizon: int, rows: Sequence[int]) -> np.ndarray:
        """内生変数のラグ以外の説明変数の値(期 × 列)。"""
        columns = [self.design.columns[r] for r in rows]
        return np.array([[self._value(table, c, step) for c in columns] for step in range(horizon)])

    def _endogenous_rows(self) -> tuple[list[np.ndarray], list[int]]:
        """ラグごとに、内生変数のラグの列の行の番号(内生変数の定義の順)とラグの次数を返す。"""
        position = {(c.variable, c.lag): r for r, c in enumerate(self.design.columns)
                    if c.block is Block.ENDOGENOUS}
        lags = sorted({lag for _, lag in position})
        rows = [np.array([position[(j, lag)] for j in self.design.endogenous]) for lag in lags]
        return rows, lags

    def _draws(self) -> tuple[np.ndarray, np.ndarray]:
        """パラメータの組を並べた係数(組 × 列 × 式)と、誤差の共分散のコレスキー因子(組 × k × k)。"""
        posterior = self.idata.posterior
        coef = posterior["coef"].transpose("chain", "draw", ...).to_numpy()
        stds = posterior["chol_stds"].transpose("chain", "draw", ...).to_numpy()
        corr = posterior["chol_corr"].transpose("chain", "draw", ...).to_numpy()
        n = coef.shape[0] * coef.shape[1]
        coef = coef.reshape(n, *coef.shape[2:])
        stds = stds.reshape(n, -1)
        corr = corr.reshape(n, *corr.shape[2:])
        cov = stds[:, :, None] * corr * stds[:, None, :]
        return coef, np.linalg.cholesky(cov)

    def _errors(self, chol: np.ndarray, horizon: int) -> np.ndarray:
        """将来の誤差(組 × 期 × 内生変数)。組 s の誤差は、将来の誤差の種と s だけから作る。"""
        k = chol.shape[1]
        errors = np.empty((chol.shape[0], horizon, k))
        for s in range(chol.shape[0]):
            z = np.random.default_rng([self.future_seed, s]).standard_normal((horizon, k))
            errors[s] = z @ chol[s].T
        return errors

    def diagnostics(self) -> Diagnostics:
        """収束の指標(7.4.3節)。係数、誤差の大きさ τ_j、誤差どうしの相関の、最も悪い値。

        - 係数は、MCMC が直接動かす z(標準正規)で測る。係数は z を定数倍して定数を足した値
          (非中心化)なので、R-hat と ESS は z と同じになる。
        - 相関は、相関行列の対角より上の成分だけで測る。対角はつねに1で、R-hat と ESS が
          計算できない(0で割る)ため。下側は上側と同じ値である。
        - R-hat・bulk-ESS・tail-ESS だけを個別に計算する。az.summary は要らない値まで計算して
          1回に20秒ほどかかるため(2026年11月22日に測定)。
        """
        posterior = self.idata.posterior
        k = len(self.design.endogenous)
        upper = np.triu_indices(k, 1)
        corr = posterior["chol_corr"].to_numpy()[..., upper[0], upper[1]]
        ds = xr.Dataset(
            {
                "z": posterior["z"],
                "chol_stds": posterior["chol_stds"],
                "corr": (("chain", "draw", "pair"), corr),
            }
        )

        stats = self.idata.sample_stats
        return Diagnostics(
            max_rhat=float(np.max(_values(az.rhat(ds)))),
            min_ess_bulk=float(np.min(_values(az.ess(ds, method="bulk")))),
            min_ess_tail=float(np.min(_values(az.ess(ds, method="tail")))),
            divergences=int(stats["diverging"].sum()),
            max_depth_share=float(stats["maxdepth_reached"].mean()),
        )

    def with_history(self, values: pd.DataFrame) -> "BayesianVARFit":
        """予測の最初のラグに用いる過去の値の一部を差し替えた写しを返す(ports.FittedModel.with_history)。

        中心化の平均(means)は推定のときの値のまま用いる。推定をやり直さないため。
        """
        missing_rows = values.index.difference(self.history.index)
        missing_columns = values.columns.difference(self.history.columns)
        if len(missing_rows) or len(missing_columns):
            raise ValueError(
                f"差し替える値が、予測の最初のラグに用いる過去の値にない：四半期 {list(map(str, missing_rows))}、"
                f"変数 {list(missing_columns)}"
            )
        if values.isna().any().any():
            raise ValueError("差し替える値に欠けた値がある")
        history = self.history.copy()
        history.loc[values.index, values.columns] = values.astype(float)
        return BayesianVARFit(self.idata, self.design, self.means, self.sigma, history, self.future_seed)

    def decompose(
        self,
        futures: Mapping[str, pd.DataFrame],
        step_hook: StepHook | None = None,
    ) -> Mapping[str, xr.Dataset]:
        """誤差を0にした経路と、各期の変化の要因ごとの内訳(ports.FittedModel.decompose)。

        組 s の t 期の変化 y_t − y_{t−1} を、次の項に分ける(値は中心化した形。差なので中心化の平均は消える)。
        - constant：定数項。treatment:g・exogenous:z：その変数のラグ0〜q の項の和。dummies：ダミー変数の項の和。
        - own_lags：自分のラグの項の和 − y_{t−1}。係数が1より小さいと、中心化した値(推定期間の平均からの
          離れ)に比例して平均の側へ引き戻す。
        - lags:l：ほかの変数 l のラグの項の和(自分の式では0)。
        - step_hook：step_hook が書き換えた後の値 − 書き換える前の値(step_hook を渡したときだけ)。
        """
        if not futures:
            raise ValueError("futures が空")
        index = future_index(futures, self.history.index)
        tables = {name: self._regressors(future) for name, future in futures.items()}
        for name, table in tables.items():
            self._check_dummies(name, table)
        coef, _ = self._draws()
        n_draws, horizon = coef.shape[0], len(index)
        endogenous = list(self.design.endogenous)
        k = len(endogenous)
        endo_means = np.array([self.means[j] for j in endogenous])

        groups: dict[str, list[int]] = {}
        for r, column in enumerate(self.design.columns):
            if column.block is not Block.ENDOGENOUS:
                groups.setdefault(_fixed_factor(column), []).append(r)
        factors = [
            FACTOR_CONSTANT,
            FACTOR_OWN_LAGS,
            *(factor_name(FACTOR_LAGS, j) for j in endogenous),
            *(f for f in groups if f != FACTOR_CONSTANT),
            *([FACTOR_STEP_HOOK] if step_hook is not None else []),
        ]
        fixed = {
            name: {
                f: np.einsum("hK,sKk->shk", self._fixed_x(table, horizon, rows), coef[:, rows, :])
                for f, rows in groups.items()
            }
            for name, table in tables.items()
        }
        endo_rows, endo_lags = self._endogenous_rows()
        last = self.history[endogenous].to_numpy(dtype=float) - endo_means

        # paths は simulate と同じく中心化を戻した形で持つ(step_hook に渡すため)
        paths = {name: np.empty((n_draws, horizon, k)) for name in futures}
        contributions = {name: np.zeros((horizon, k, len(factors))) for name in futures}
        position = {f: i for i, f in enumerate(factors)}
        own = np.eye(k, dtype=bool)
        for step in range(horizon):
            for name, path in paths.items():
                centered = path[:, :step, :] - endo_means
                previous = centered[:, step - 1, :] if step > 0 else np.broadcast_to(last[-1], (n_draws, k))
                # lag_terms[s, l, j]：変数 l のラグの項が式 j に入る分(ラグについて足す)
                lag_terms = np.zeros((n_draws, k, k))
                for row, lag in zip(endo_rows, endo_lags):
                    if step - lag >= 0:
                        x = centered[:, step - lag, :]
                    else:
                        x = np.broadcast_to(last[len(last) + step - lag], (n_draws, k))
                    lag_terms += x[:, :, None] * coef[:, row, :]
                parts = {f: fixed[name][f][:, step, :] for f in groups}
                parts[FACTOR_OWN_LAGS] = np.einsum("sjj->sj", lag_terms) - previous
                for l, variable in enumerate(endogenous):
                    parts[factor_name(FACTOR_LAGS, variable)] = np.where(own[l], 0.0, lag_terms[:, l, :])
                path[:, step, :] = previous + sum(parts.values()) + endo_means
                for f, value in parts.items():
                    contributions[name][step, :, position[f]] = value.mean(axis=0)
            if step_hook is not None:
                before = {name: path[:, step, :].copy() for name, path in paths.items()}
                step_hook(step, paths)
                for name, path in paths.items():
                    change = path[:, step, :] - before[name]
                    contributions[name][step, :, position[FACTOR_STEP_HOOK]] = change.mean(axis=0)

        coords = {"period": [str(q) for q in index], "variable": endogenous, "factor": factors}
        return {
            name: xr.Dataset(
                {
                    "start": ("variable", last[-1] + endo_means),
                    "path": (("period", "variable"), path.mean(axis=0)),
                    "contribution": (("period", "variable", "factor"), contributions[name]),
                },
                coords=coords,
            )
            for name, path in paths.items()
        }

    def history_terms(self, data: pd.DataFrame) -> xr.Dataset:
        """推定期間の各期の変化の要因ごとの項(ports.FittedModel.history_terms)。

        data から推定のときと同じ説明変数の行列を作り直し、係数の事後平均を掛ける。要因の分け方は decompose と
        同じ(own_lags は自分のラグの項 − y_{t−1})。係数について線形のため、組ごとの項の平均と同じになる。
        """
        names = list(dict.fromkeys(c.variable for c in self.design.columns if c.block is not Block.CONSTANT))
        missing = set(names) - set(data.columns)
        if missing:
            raise ValueError(f"data に列がない: {sorted(missing)}")
        tail = data[self.history.columns].iloc[-len(self.history):]
        if not tail.index.equals(self.history.index) or not np.allclose(
            tail.to_numpy(dtype=float), self.history.to_numpy(dtype=float)
        ):
            raise ValueError("data の最後の期が、推定に用いたデータと一致しない")
        centered = data.astype(float).copy()
        for name, mean in self.means.items():
            if name in centered.columns:
                centered[name] = centered[name] - mean
        start = self.design.max_lag
        index = data.index[start:]

        def column_values(column: Column) -> np.ndarray:
            if column.block is Block.CONSTANT:
                return np.ones(len(index))
            return _lagged(centered, column.variable, column.lag, start)

        x = np.column_stack([column_values(c) for c in self.design.columns])
        coef, _ = self._draws()
        mean_coef = coef.mean(axis=0)
        endogenous = list(self.design.endogenous)
        k = len(endogenous)
        y = np.column_stack([_lagged(centered, j, 0, start) for j in endogenous])
        previous = np.column_stack([_lagged(centered, j, 1, start) for j in endogenous])

        parts: dict[str, np.ndarray] = {}
        lag_terms = np.zeros((len(index), k, k))  # [t, l, j]：変数 l のラグの項が式 j に入る分
        for r, column in enumerate(self.design.columns):
            term = x[:, r, None] * mean_coef[r, :]
            if column.block is Block.ENDOGENOUS:
                lag_terms[:, endogenous.index(column.variable), :] += term
            else:
                factor = _fixed_factor(column)
                parts[factor] = parts.get(factor, 0.0) + term
        own = np.eye(k, dtype=bool)
        parts[FACTOR_OWN_LAGS] = np.einsum("tjj->tj", lag_terms) - previous
        for l, name in enumerate(endogenous):
            parts[factor_name(FACTOR_LAGS, name)] = np.where(own[l], 0.0, lag_terms[:, l, :])
        factors = [
            FACTOR_CONSTANT,
            FACTOR_OWN_LAGS,
            *(factor_name(FACTOR_LAGS, j) for j in endogenous),
            *(f for f in parts if f not in (FACTOR_CONSTANT, FACTOR_OWN_LAGS) and not f.startswith(FACTOR_LAGS)),
        ]
        treatments = list(dict.fromkeys(c.variable for c in self.design.columns if c.block is Block.TREATMENT))
        periods = [str(q) for q in index]
        return xr.Dataset(
            {
                "term": (("period", "variable", "factor"), np.stack([parts[f] for f in factors], axis=-1)),
                "change": (("period", "variable"), y - previous),
                "treatment_value": (
                    ("period", "treatment"),
                    np.column_stack([_lagged(centered, g, 0, start) for g in treatments]),
                ),
            },
            coords={"period": periods, "variable": endogenous, "factor": factors, "treatment": treatments},
        )

    def coefficient_summary(self) -> pd.DataFrame:
        """係数を式と要因ごとにラグについて足し、組の分布を要約した表(ports.FittedModel.coefficient_summary)。"""
        coef, _ = self._draws()
        endogenous = list(self.design.endogenous)
        rows = []
        for c, equation in enumerate(endogenous):
            groups: dict[str, list[int]] = {}
            for r, column in enumerate(self.design.columns):
                if column.block is Block.DUMMY:
                    continue
                if column.block is Block.ENDOGENOUS:
                    if column.variable == equation:
                        factor = FACTOR_OWN_LAGS
                    else:
                        factor = factor_name(FACTOR_LAGS, column.variable)
                else:
                    factor = _fixed_factor(column)
                groups.setdefault(factor, []).append(r)
            for factor, members in groups.items():
                values = coef[:, members, c].sum(axis=1)
                rows.append(
                    {
                        "equation": equation,
                        "factor": factor,
                        "mean": float(values.mean()),
                        "q05": float(np.quantile(values, 0.05)),
                        "q95": float(np.quantile(values, 0.95)),
                    }
                )
        return pd.DataFrame(rows, columns=["equation", "factor", "mean", "q05", "q95"])

    def to_dataset(self) -> xr.Dataset:
        """保存できる形にする(results/forecast/fit.nc)。restore で読み直すと、同じ予測と収束の指標になる。

        - MCMC の結果は、予測と収束の指標に要るものだけを残す(係数 coef と z、誤差の大きさ chol_stds、
          誤差どうしの相関 chol_corr、発散と歩数の上限)。名前の前に posterior_ と stats_ を付ける。
        - 行列の設計は、予測に要る列の定義だけを attrs に JSON で書く(y と x は残さない)。
        - 中心化の平均と尺度 σ_j は scaled の次元、推定の最後の max_lag 期は history_period と
          history_column の次元に置く。将来の誤差の種は attrs に書く。
        """
        posterior, stats = self.idata.posterior, self.idata.sample_stats
        data = {f"{POSTERIOR}{name}": _plain(posterior[name]) for name in POSTERIOR_KEEP}
        data |= {f"{STATS}{name}": _plain(stats[name]) for name in STATS_KEEP}
        scaled = list(self.means)
        data["means"] = ("scaled", [self.means[n] for n in scaled])
        data["sigma"] = ("scaled", [self.sigma.get(n, np.nan) for n in scaled])
        data["history"] = (("history_period", "history_column"), self.history.to_numpy(dtype=float))
        d = self.design
        attrs = {
            "endogenous": json.dumps(list(d.endogenous), ensure_ascii=False),
            "columns": json.dumps([_column_record(c) for c in d.columns], ensure_ascii=False),
            "dropped": json.dumps([_column_record(c) for c in d.dropped], ensure_ascii=False),
            "merged": json.dumps([[_column_record(a), _column_record(b)] for a, b in d.merged], ensure_ascii=False),
            "max_lag": d.max_lag,
            "future_seed": self.future_seed,
        }
        coords = {
            "scaled": scaled,
            "history_period": [str(q) for q in self.history.index],
            "history_column": list(self.history.columns),
        }
        return xr.Dataset(data, coords=coords, attrs=attrs)


POSTERIOR, STATS = "posterior_", "stats_"
POSTERIOR_KEEP = ("coef", "z", "chol_stds", "chol_corr")
STATS_KEEP = ("diverging", "maxdepth_reached")
"""保存する MCMC の結果(予測には coef・chol_stds・chol_corr、収束の指標には z・chol_stds・chol_corr と2つの統計)。"""


def _fixed_factor(column: Column) -> str:
    """内生変数のラグ以外の列が入る要因の名前(decompose・coefficient_summary)。"""
    match column.block:
        case Block.CONSTANT:
            return FACTOR_CONSTANT
        case Block.TREATMENT:
            return factor_name(FACTOR_TREATMENT, column.variable)
        case Block.EXOGENOUS:
            return factor_name(FACTOR_EXOGENOUS, column.variable)
        case Block.DUMMY:
            return FACTOR_DUMMIES
    raise ValueError(f"内生変数のラグの列は要因の名前を持たない：{column.label}")


def _plain(array: xr.DataArray) -> xr.DataArray:
    """attrs を外した DataArray。MCMC の結果の attrs には NetCDF に書けない値が入ることがあるため。"""
    return array.drop_attrs() if hasattr(array, "drop_attrs") else array.copy(deep=False).assign_attrs({})


def _column_record(column: Column) -> list:
    return [column.block.value, column.variable, column.lag]


def _column_from(record: Sequence) -> Column:
    block, variable, lag = record
    return Column(Block(block), variable, int(lag))


def _values(stat: xr.Dataset) -> np.ndarray:
    """指標の Dataset のすべての変数の値を1列に並べる。

    計算できない値(NaN)が混ざれば、np.max・np.min も NaN になり、Diagnostics.converged は偽になる。
    目安を満たすかが分からない回を、満たしたとみなさないため。
    """
    return np.concatenate([stat[name].to_numpy().ravel() for name in stat.data_vars])


TARGET_ACCEPTS = (0.8, 0.9, 0.95)
"""歩幅を合わせるときの目標(target_accept)を上げる順(7.4.3節「目安を満たさないとき」)。

最初は nutpie の既定の0.8で推定し、発散があれば次の値で推定し直す。最後の値でも発散が残れば止める。
"""

LENGTH_FACTOR = 2
"""R-hat か ESS が目安を満たさないとき、ウォームアップの回数と取り出す組の数に掛ける倍率
(7.4.3節「目安を満たさないとき」)。発散がなくなった目標で、1回だけこの倍率で推定し直す。
"""


class BayesianVAR(Forecaster):
    """Bayesian VAR の推定(7.3節、7.4節)。

    Args:
        chains, draws, tune: MCMC のチェーンの数、1本あたりに取り出す組の数、ウォームアップの回数。
        seed: 乱数の種。MCMC の種と将来の誤差の種を、ここから別々に作る。
        target_accept: 歩幅を合わせるときの目標(平均の受け入れ確率)。TARGET_ACCEPTS のどれか。
    """

    def __init__(
        self, chains: int, draws: int, tune: int, seed: int, target_accept: float = TARGET_ACCEPTS[0]
    ) -> None:
        if target_accept not in TARGET_ACCEPTS:
            raise ValueError(f"target_accept は {TARGET_ACCEPTS} のどれかとする：{target_accept}")
        self.chains = chains
        self.draws = draws
        self.tune = tune
        self.target_accept = target_accept
        mcmc_seed, future_seed = np.random.SeedSequence(seed).generate_state(2)
        self.mcmc_seed = int(mcmc_seed)
        self.future_seed = int(future_seed)

    def fit(
        self,
        data: pd.DataFrame,
        specs: Sequence[VariableSpec],
        hyperparams: Hyperparams,
    ) -> BayesianVARFit:
        """尺度と中心化 → 行列 → 事前分布 → MCMC の順に行う。"""
        roles = Roles.from_specs(specs)
        missing = set(roles.scaled + roles.dummies) - set(data.columns)
        if missing:
            raise ValueError(f"data に列がない: {sorted(missing)}")
        if data[list(roles.scaled + roles.dummies)].isna().any().any():
            raise ValueError("data に欠けた値がある")

        sigma = {name: ar_scale(data, name, hyperparams.p, roles.dummies) for name in roles.scaled}
        means = {name: float(data[name].mean()) for name in roles.scaled}
        centered = data.copy()
        for name, mean in means.items():
            centered[name] = data[name] - mean

        d = design(centered, roles, hyperparams)
        prior_mean, prior_sd = prior(d, sigma, hyperparams)
        with build_model(d, prior_mean, prior_sd, sigma):
            idata = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                nuts_sampler="nutpie",
                target_accept=self.target_accept,
                random_seed=self.mcmc_seed,
                progressbar=False,
            )
        return BayesianVARFit(
            idata=idata,
            design=d,
            means=means,
            sigma=sigma,
            history=data.iloc[-d.max_lag :],
            future_seed=self.future_seed,
        )

    def restore(self, dataset: xr.Dataset) -> BayesianVARFit:
        """to_dataset で保存したものから、推定を終えたモデルを作り直す。MCMC は回さない。

        将来の誤差の種は保存した値を用い、この BayesianVAR の種は使わない。本体の予測と感度分析で
        同じ誤差を使うため(7.4.4節)。行列の y と x は保存していないため空にする(予測には使わない)。
        """
        posterior = xr.Dataset({name: dataset[f"{POSTERIOR}{name}"] for name in POSTERIOR_KEEP})
        stats = xr.Dataset({name: dataset[f"{STATS}{name}"] for name in STATS_KEEP})
        attrs = dataset.attrs
        endogenous = tuple(json.loads(attrs["endogenous"]))
        columns = tuple(_column_from(r) for r in json.loads(attrs["columns"]))
        d = Design(
            y=np.empty((0, len(endogenous))),
            x=np.empty((0, len(columns))),
            index=pd.PeriodIndex([], freq=QUARTER_FREQ),
            endogenous=endogenous,
            columns=columns,
            dropped=tuple(_column_from(r) for r in json.loads(attrs["dropped"])),
            merged=tuple((_column_from(a), _column_from(b)) for a, b in json.loads(attrs["merged"])),
            max_lag=int(attrs["max_lag"]),
        )
        scaled = [str(n) for n in dataset["scaled"].to_numpy()]
        history = pd.DataFrame(
            dataset["history"].to_numpy(),
            index=pd.PeriodIndex([str(q) for q in dataset["history_period"].to_numpy()], freq=QUARTER_FREQ),
            columns=[str(c) for c in dataset["history_column"].to_numpy()],
        )
        sigma = {n: float(v) for n, v in zip(scaled, dataset["sigma"].to_numpy()) if not np.isnan(v)}
        return BayesianVARFit(
            idata=SimpleNamespace(posterior=posterior, sample_stats=stats),
            design=d,
            means={n: float(v) for n, v in zip(scaled, dataset["means"].to_numpy())},
            sigma=sigma,
            history=history,
            future_seed=int(attrs["future_seed"]),
        )
