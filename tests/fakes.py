"""application のテストに使う偽物の部品(README 3章 tests/)。

ports.py の抽象クラスを受け継ぐため、ports の形を変えたときは、ここも直さないと動かない。
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from application.ports import (
    DataSource,
    Diagnostics,
    FittedModel,
    Forecaster,
    ProjectedVariablePlugin,
    SeasonalAdjustment,
    StepHook,
    TreatmentVariablePlugin,
    VariablePlugin,
)
from core.hyperparams import Hyperparams
from core.scenario import Destination
from core.variable_spec import Role, VariableSpec

CONVERGED = Diagnostics(
    max_rhat=1.001, min_ess_bulk=1000.0, min_ess_tail=1000.0, divergences=0, max_depth_share=0.0
)
"""収束の目安をすべて満たす指標。"""


class FakeDataSource(DataSource):
    """ネットにつながず、決まった表を返す取得先。fetch の呼ばれ方を記録する。"""

    def __init__(self, name: str, tables: Mapping[str, pd.DataFrame]) -> None:
        self._name = name
        self._tables = dict(tables)
        self.fetch_calls: list[frozenset[str]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def keys(self) -> frozenset[str]:
        return frozenset(self._tables)

    def fetch(self, refetch: frozenset[str] = frozenset()) -> None:
        self.fetch_calls.append(refetch)

    def load(self, key: str) -> pd.DataFrame:
        return self._tables[key].copy()


class FakeVariablePlugin(VariablePlugin):
    """決まった系列を返す変数のプラグイン。build_history に渡された取得先を記録する。"""

    def __init__(
        self,
        spec: VariableSpec,
        history: pd.Series,
        sources: tuple[str, ...] = (),
        components: Mapping[str, SeasonalAdjustment] | None = None,
        excluded: pd.DataFrame | None = None,
    ) -> None:
        self._spec = spec
        self._history = history
        self._sources = sources
        self._components = dict(components or {})
        self._excluded = excluded if excluded is not None else pd.DataFrame()
        self.received: list[frozenset[str]] = []

    @property
    def spec(self) -> VariableSpec:
        return self._spec

    @property
    def sources(self) -> tuple[str, ...]:
        return self._sources

    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        self.received.append(frozenset(sources))
        return self._history.copy()

    @property
    def component_adjustments(self) -> Mapping[str, SeasonalAdjustment]:
        return self._components

    @property
    def excluded_components(self) -> pd.DataFrame:
        return self._excluded


class FakeProjectedPlugin(FakeVariablePlugin, ProjectedVariablePlugin):
    """外生変数の偽物。未来の値は最後の値のまま延ばす。"""

    def build_future(
        self, history: pd.Series, sources: Mapping[str, DataSource], horizon: pd.PeriodIndex
    ) -> pd.Series:
        return pd.Series(history.iloc[-1], index=horizon, name=history.name)


class FakeTreatmentPlugin(FakeProjectedPlugin, TreatmentVariablePlugin):
    """処置変数の偽物。上乗せ分の入れ先は、指定がなければ産業向け政府支出とする。"""

    def __init__(
        self,
        spec: VariableSpec,
        history: pd.Series,
        sources: tuple[str, ...] = (),
        destination: Destination = Destination.INDUSTRY_SPENDING,
    ) -> None:
        super().__init__(spec, history, sources)
        self._destination = destination

    @property
    def destination(self) -> Destination:
        return self._destination


ROADMAP_FIXTURE = Path(__file__).parent / "fixtures" / "roadmap_items.csv"
"""Research-Spec.md 5.1節の表の書き写し。"""

OUTLOOK = {"消費者物価上昇率": [2.1, 2.2, 2.2, 2.1, 2.1], "賃金上昇率": [3.1, 2.5, 2.5, 2.4, 2.3]}
"""Research-Spec.md 5章の表の、2027〜2031年度の消費者物価上昇率と賃金上昇率(%)。"""


def scenario_sources() -> dict[str, DataSource]:
    """シナリオの入力に用いる取得先の偽物。値は仕様書5章・5.1節の表による。

    内閣府の試算は2027〜2031年度、官民投資額は tests/fixtures/roadmap_items.csv、既存の枠組みは
    5章の上乗せ分の作り方の5.(10兆円を7年、20兆円を10年)。
    """
    raw = pd.read_csv(ROADMAP_FIXTURE, comment="#", dtype=str, keep_default_na=False)
    roadmap = raw[["field", "name"]].copy()
    roadmap["amount"] = pd.to_numeric(raw["amount"].replace("", None))
    roadmap["end_fiscal_year"] = pd.to_numeric(raw["end_fiscal_year"].replace("", None)).astype("Int64")
    roadmap["page"] = 1
    outlook = pd.DataFrame(OUTLOOK, index=pd.period_range("2027", periods=5, freq="Y"))
    columns = ["name", "amount", "years", "amount_page", "years_page"]
    return {
        "cao_shisan": FakeDataSource("cao_shisan", {"keisuuhyo": outlook}),
        "roadmap": FakeDataSource("roadmap", {"investment": roadmap}),
        "cao_taisaku": FakeDataSource(
            "cao_taisaku",
            {"framework": pd.DataFrame([["AI・半導体産業基盤強化フレーム", 10.0, 7, 1, 1]], columns=columns)},
        ),
        "cas_gx": FakeDataSource(
            "cas_gx", {"framework": pd.DataFrame([["GX経済移行債", 20.0, 10, 1, 1]], columns=columns)}
        ),
    }


class FakeFit(FittedModel):
    """決まった経路を返す推定の結果。経路は、起点の最後の値を中心に spread の幅で散らばる。"""

    def __init__(self, last: pd.Series, spread: float, diagnostics: Diagnostics | None, n_draws: int):
        self.last = last
        self.spread = spread
        self._diagnostics = diagnostics
        self.n_draws = n_draws
        self.futures: list[pd.DataFrame] = []

    def simulate(
        self, futures: Mapping[str, pd.DataFrame], step_hook: StepHook | None = None
    ) -> Mapping[str, xr.DataArray]:
        arrays = {}
        for name, future in futures.items():
            self.futures.append(future)
            noise = np.random.default_rng(0).standard_normal((self.n_draws, len(future), len(self.last)))
            arrays[name] = self.last.to_numpy()[None, None, :] + self.spread * noise
        # 本物と同じく、1期ごとに全シナリオを計算してから step_hook を呼ぶ(書き換えた値が戻り値に残る)
        if step_hook is not None:
            for step in range(len(next(iter(futures.values())))):
                step_hook(step, arrays)
        return {
            name: xr.DataArray(
                values,
                dims=("draw", "period", "variable"),
                coords={"period": [str(q) for q in futures[name].index], "variable": list(self.last.index)},
            )
            for name, values in arrays.items()
        }

    def diagnostics(self) -> Diagnostics | None:
        return self._diagnostics

    def to_dataset(self) -> xr.Dataset:
        return xr.Dataset({"last": ("variable", self.last.to_numpy())}, coords={"variable": list(self.last.index)})

    def decompose(self, futures, step_hook=None):
        """経路は起点の値のまま動かず、内訳は定数項だけで0とする。受け取った future は記録する。"""
        out = {}
        for name, future in futures.items():
            self.futures.append(future)
            periods = [str(q) for q in future.index]
            variables = list(self.last.index)
            out[name] = xr.Dataset(
                {
                    "start": ("variable", self.last.to_numpy()),
                    "path": (("period", "variable"), np.tile(self.last.to_numpy(), (len(periods), 1))),
                    "contribution": (
                        ("period", "variable", "factor"), np.zeros((len(periods), len(variables), 1))
                    ),
                },
                coords={"period": periods, "variable": variables, "factor": ["constant"]},
            )
        return out

    def coefficient_summary(self) -> pd.DataFrame:
        """自分のラグの係数の和だけを、どの式も1とする。"""
        return pd.DataFrame(
            {"equation": list(self.last.index), "factor": "own_lags", "mean": 1.0, "q05": 1.0, "q95": 1.0}
        )


class FakeForecaster(Forecaster):
    """受け取ったデータとハイパーパラメータを記録し、決まった経路を返す予測の手法。

    Args:
        spread: ハイパーパラメータから経路の幅を決める関数。幅が実績の動きに合うほど点数がよくなる。
        diagnostics: ハイパーパラメータから収束の指標を決める関数。None ならランダムウォークのように None を返す。
        n_draws: 経路の数。
    """

    def __init__(
        self,
        spread: Callable[[Hyperparams], float] = lambda hp: 1.0,
        diagnostics: Callable[[Hyperparams], Diagnostics] | None = lambda hp: CONVERGED,
        n_draws: int = 200,
    ) -> None:
        self.spread = spread
        self.diagnostics = diagnostics
        self.n_draws = n_draws
        self.calls: list[tuple[pd.DataFrame, Hyperparams]] = []
        self.fits: list[FakeFit] = []
        self.restored: list[FakeFit] = []

    def fit(self, data: pd.DataFrame, specs: Sequence[VariableSpec], hyperparams: Hyperparams) -> FittedModel:
        self.calls.append((data, hyperparams))
        endogenous = [s.name for s in specs if s.role is Role.ENDOGENOUS]
        diagnostics = self.diagnostics(hyperparams) if self.diagnostics else None
        fit = FakeFit(data[endogenous].iloc[-1], self.spread(hyperparams), diagnostics, self.n_draws)
        self.fits.append(fit)
        return fit

    def restore(self, dataset: xr.Dataset) -> FittedModel:
        """to_dataset で保存した起点の値から作り直す(経路の幅は1、収束の指標はなし)。"""
        last = dataset["last"].to_series()
        last.index = list(last.index)
        fit = FakeFit(last, 1.0, None, self.n_draws)
        self.restored.append(fit)
        return fit
