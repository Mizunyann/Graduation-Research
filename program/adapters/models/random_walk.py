"""ランダムウォーク(Research-Spec.md 4章の3.)。検証で Bayesian VAR と比べる相手。

h 期先の予測分布は、平均が起点の実績値、標準偏差が √h·s の正規分布とする(core/metrics.py)。
ここでは、その分布に従う経路を乱数で作る。経路の数は Bayesian VAR の経路と同じにする。
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from adapters.models.common import future_index
from application.ports import Diagnostics, FittedModel, Forecaster, StepHook
from core.hyperparams import Hyperparams
from core.metrics import step_sd
from core.variable_spec import Role, VariableSpec

_NOT_SAVED = "ランダムウォークは本体の予測と感度分析で使わないため、保存しない"


class RandomWalkFit(FittedModel):
    """推定を終えたランダムウォーク。

    Attributes:
        endogenous: 内生変数の名前(fit に渡した specs の順)。
        origin_values: 起点の実績値(内生変数の順)。
        step_sds: 1期ごとの変化の標本標準偏差 s(内生変数の順)。
        origin: 起点の四半期。
        n_draws: 経路の数。
        future_seed: 将来の誤差の種。
    """

    def __init__(
        self,
        endogenous: Sequence[str],
        origin_values: np.ndarray,
        step_sds: np.ndarray,
        origin: pd.Period,
        n_draws: int,
        future_seed: int,
    ) -> None:
        self.endogenous = tuple(endogenous)
        self.origin_values = np.asarray(origin_values, dtype=float)
        self.step_sds = np.asarray(step_sds, dtype=float)
        self.origin = origin
        self.n_draws = n_draws
        self.future_seed = future_seed

    def simulate(
        self,
        futures: Mapping[str, pd.DataFrame],
        step_hook: StepHook | None = None,
    ) -> Mapping[str, xr.DataArray]:
        """経路を作る。h 期先の値は、起点の実績値に N(0, s²) の変化を h 期分足したもの。

        futures の値は使わず、行を予測の期間として、名前をシナリオの名前として使う。
        どのシナリオにも同じ経路を返す。step_hook は使わない。

        組の番号 draw は、出力の "draw" 次元の番号である。BayesianVARFit.simulate の組 s
        (すべてのチェーンの組を並べた通し番号)に当たり、乱数は同じく
        default_rng([将来の誤差の種, draw]) から作る。乱数は期の順に作るため、予測する期の数を
        変えても、同じ期の値は変わらない。
        """
        index = future_index(futures, pd.period_range(end=self.origin, periods=1, freq=self.origin.freq))
        horizon, k = len(index), len(self.endogenous)
        path = np.empty((self.n_draws, horizon, k))
        for draw in range(self.n_draws):
            z = np.random.default_rng([self.future_seed, draw]).standard_normal((horizon, k))
            path[draw] = z.cumsum(axis=0)
        path = self.origin_values + path * self.step_sds

        coords = {
            "draw": np.arange(self.n_draws),
            "period": [str(q) for q in index],
            "variable": list(self.endogenous),
        }
        paths = xr.DataArray(path, coords=coords, dims=("draw", "period", "variable"))
        return {name: paths.copy() for name in futures}

    def diagnostics(self) -> Diagnostics | None:
        """MCMC を行わないため、収束の指標はない。"""
        return None

    def to_dataset(self) -> xr.Dataset:
        raise NotImplementedError(_NOT_SAVED)


class RandomWalk(Forecaster):
    """ランダムウォークの推定。推定といっても、変数ごとに s を求めるだけ。

    Args:
        n_draws: 経路の数。Bayesian VAR の経路の数(chains × draws)と同じにする(4章の3.)。
        seed: 乱数の種。Bayesian VAR と同じ値を渡してよい。将来の誤差の種は、Bayesian VAR が
            同じ seed から作る2つの種(MCMC の種と将来の誤差の種)と重ならないように、
            SeedSequence(seed).generate_state(3) の3つ目とする。
    """

    def __init__(self, n_draws: int, seed: int) -> None:
        if n_draws < 1:
            raise ValueError(f"経路の数は1以上とする: {n_draws}")
        self.n_draws = n_draws
        self.future_seed = int(np.random.SeedSequence(seed).generate_state(3)[2])

    def fit(
        self,
        data: pd.DataFrame,
        specs: Sequence[VariableSpec],
        hyperparams: Hyperparams,
    ) -> RandomWalkFit:
        """内生変数ごとに、起点の実績値と s を求める。hyperparams は使わない。"""
        endogenous = tuple(s.name for s in specs if s.role is Role.ENDOGENOUS)
        if not endogenous:
            raise ValueError("内生変数がない")
        missing = set(endogenous) - set(data.columns)
        if missing:
            raise ValueError(f"data に列がない: {sorted(missing)}")
        values = data[list(endogenous)]
        if values.isna().any().any():
            raise ValueError("data に欠けた値がある")
        return RandomWalkFit(
            endogenous=endogenous,
            origin_values=values.iloc[-1].to_numpy(dtype=float),
            step_sds=np.array([step_sd(values[name].to_numpy()) for name in endogenous]),
            origin=data.index[-1],
            n_draws=self.n_draws,
            future_seed=self.future_seed,
        )

    def restore(self, dataset: xr.Dataset) -> RandomWalkFit:
        raise NotImplementedError(_NOT_SAVED)
