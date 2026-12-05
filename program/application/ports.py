"""application が外側に求める機能のうち、実装が複数あるものの形(README 3章)。

application の処理はここの抽象クラスだけを用いて書き、具体的な実装は adapters が受け持つ。
application は adapters を import しない。

系列の索引は、四半期の pandas.PeriodIndex(freq="Q-DEC")とする。
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from core.hyperparams import Hyperparams
from core.scenario import Destination
from core.variable_spec import VariableSpec


@dataclass(frozen=True)
class SeasonalAdjustment:
    """X-13ARIMA-SEATS を1つの系列にかけた結果(Research-Spec.md 3章「季節調整」)。

    季節調整の実装は1つだが、変数のプラグイン(VariablePlugin.component_adjustments)の戻り値の形でもあるため、
    ここに置く。preprocess に置くと、preprocess が ports を import しているため、import が輪になる。

    Attributes:
        adjusted: 季節調整済みの系列(元の水準)。
        qs_pvalue: QS検定の p 値(原系列・全期間)。
        arima_model: 自動で選ばれた ARIMA モデルの型。例："(0 1 1)(0 1 1)"。
        log_transform: 自動の判定で対数をとったかどうか。
        outliers: 自動で検出された外れ値。例：("LS2008.4", "AO2011.1")。
    """

    adjusted: pd.Series
    qs_pvalue: float
    arima_model: str
    log_transform: bool
    outliers: tuple[str, ...]


# ---------------------------------------------------------------------------
# データの取得
# ---------------------------------------------------------------------------


class DataSource(ABC):
    """1つの取得先(Research-Spec.md 8章)。

    ネットにつなぐのは fetch だけとし、preprocess は load で data/raw/ を読むだけにする。
    保存先のディレクトリは、main.py が設定から渡す。
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """取得先の識別子。プラグインはこの名前で取得先を指定する。"""

    @property
    @abstractmethod
    def keys(self) -> frozenset[str]:
        """取得するものの名前の一覧。load の key と、fetch の refetch に使う。"""

    @abstractmethod
    def fetch(self, refetch: frozenset[str] = frozenset()) -> None:
        """データを取得して data/raw/ に保存する。

        すでにあるファイルは取り直さない。一度取得したデータを、この研究で用いたデータとして
        固定するため(README 3章 data/raw/)。手で置くファイルの場合は、ファイルがあるかどうかを
        確かめ、なければ取得先の URL を示して止まる(例外を投げる)。

        Args:
            refetch: 取り直すものの名前(keys の一部)。手で置くファイルでは、置き直したファイルの
                記録を更新する。
        """

    @abstractmethod
    def load(self, key: str) -> pd.DataFrame:
        """data/raw/ から、元の頻度・元の単位のまま読む。

        Args:
            key: 取得先ごとの系列(または表)の名前。
        """


# ---------------------------------------------------------------------------
# 変数のプラグイン
# ---------------------------------------------------------------------------


class VariablePlugin(ABC):
    """1つの変数に固有の処理(README 3章 adapters/variables/)。

    変数の間で同じ手順で済む処理(季節調整、自然対数の100倍、ダミー変数の作成)は書かない。
    """

    @property
    @abstractmethod
    def spec(self) -> VariableSpec:
        """変数の性質の宣言。"""

    @property
    @abstractmethod
    def sources(self) -> tuple[str, ...]:
        """用いる取得先の名前(DataSource.name)。"""

    @abstractmethod
    def build_history(self, sources: Mapping[str, DataSource]) -> pd.Series:
        """過去の系列を作る(Research-Spec.md 2章の前処理の1.〜4.)。

        Args:
            sources: 取得先の名前から DataSource への対応。self.sources の名前をすべて含む。

        Returns:
            四半期の、元の水準の系列(季節調整と対数をとる前)。名前は spec.name とする。
            季節調整の区分が PUBLISHED の変数は、公表されている季節調整済みの系列を返す。
            COMPONENTS の変数は、構成要素ごとに季節調整をかけてから作った系列を返す。
        """

    @property
    def component_adjustments(self) -> Mapping[str, SeasonalAdjustment]:
        """build_history の中で構成要素に自分でかけた季節調整の結果(構成要素の名前 → 結果)。

        preprocess が、変数ごとの季節調整の記録(seasonal.csv)に「変数の名前:構成要素の名前」の行として
        加える。構成要素に自分で季節調整をかけない変数は、既定のまま空を返す。
        """
        return {}

    @property
    def excluded_components(self) -> pd.DataFrame:
        """build_history で構成要素を合成するときに、値がなく外した構成要素とその重み。

        行は外した構成要素がある四半期、列は構成要素の名前(表に書く日本語の名前)、値は外した重み
        (全構成要素の合計に占める割合。0〜1)。その期に外していない構成要素は欠けた値とする。
        preprocess が data/processed/excluded_components.csv に書き、describe が表にする
        (Research-Spec.md 6.3節の「値がない国・期間の扱い」の限界)。構成要素を外さない変数は、既定のまま空を返す。
        """
        return pd.DataFrame()


class ProjectedVariablePlugin(VariablePlugin):
    """未来の値の作り方も持つプラグイン。外生変数と処置変数はこれで実装する。

    シナリオAの伸び率とシナリオBの上乗せ分は全処置変数に同じ手順で当てるため、ここには書かない
    (Research-Spec.md 5章)。
    """

    @abstractmethod
    def build_future(
        self,
        history: pd.Series,
        sources: Mapping[str, DataSource],
        horizon: pd.PeriodIndex,
    ) -> pd.Series:
        """未来の値のうち、変数ごとに作り方が違う部分を作る。

        外生変数は見通しの出典からの値(6.3節)、処置変数は2026年度の残りの両シナリオ共通の値
        (5章)である。

        Args:
            history: 季節調整をかけた後の、元の水準の過去の系列。
            sources: build_history と同じ。
            horizon: 値を作る四半期。役割から application が決める。

        Returns:
            horizon の四半期ちょうどの値。季節調整済みの元の水準で返す。
        """


class TreatmentVariablePlugin(ProjectedVariablePlugin):
    """処置変数のプラグイン。シナリオBの上乗せ分の入れ先を宣言する(Research-Spec.md 5章)。

    application の scenario_inputs は、この宣言を見て、core.scenario が入れ先ごとに求めた上乗せ分を
    処置変数に足す。変数の名前と入れ先の名前を突き合わせる決まりには頼らない。
    """

    @property
    @abstractmethod
    def destination(self) -> Destination:
        """上乗せ分の入れ先。Destination.EXCLUDED は処置変数にならないため返さない。"""


# ---------------------------------------------------------------------------
# 予測の手法
# ---------------------------------------------------------------------------

StepHook = Callable[[int, Mapping[str, np.ndarray]], None]
"""simulate と decompose が1期ごとに呼ぶ処理。シナリオBの債務残高の置き換え(7.6節)と、日銀保有割合の
切り詰め(7.4.4節)に用いる。

引数は (step, paths)。step は予測の何期目か(0 始まり)、paths はシナリオ名から
(パラメータの組, 期, 内生変数) の配列への対応で、step 期までの値が入っている。
hook は paths[シナリオ名][:, step, :] を書き換えてよく、書き換えた値が次の期のラグになる。
値の形は simulate の戻り値と同じ(中心化を戻した、モデルに入れる形)。
"""


@dataclass(frozen=True)
class Diagnostics:
    """MCMC 1回の収束の指標(Research-Spec.md 7.4.3節「収束の確かめ方」)。

    すべてのパラメータ(係数、誤差の大きさ τ_j、誤差どうしの相関)のうち最も悪い値を持つ。
    validate は1回1行の表(diagnostics.csv)に、forecast は meta.json に書く。どちらも欄の名前を
    そのまま列名・キーにして、2つの出力の食い違いを防ぐ。

    Attributes:
        max_rhat: R-hat(順位に直した改良版)の最大値。目安は RHAT_LIMIT 未満。
        min_ess_bulk: bulk-ESS の最小値。目安は ESS_LIMIT 以上。
        min_ess_tail: tail-ESS の最小値。目安は ESS_LIMIT 以上。
        divergences: 発散の数。目安は0。
        max_depth_share: NUTS の1回の移動が歩数の上限に達した割合。記録するだけで目安には含めない。
    """

    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    divergences: int
    max_depth_share: float

    RHAT_LIMIT = 1.01
    ESS_LIMIT = 400.0

    @property
    def converged(self) -> bool:
        """3つの目安(R-hat、ESS、発散)をすべて満たすか。"""
        return (
            self.max_rhat < self.RHAT_LIMIT
            and min(self.min_ess_bulk, self.min_ess_tail) >= self.ESS_LIMIT
            and self.divergences == 0
        )


class FittedModel(ABC):
    """推定を終えたモデル。"""

    @abstractmethod
    def diagnostics(self) -> Diagnostics | None:
        """MCMC の収束の指標。MCMC を行わない手法(ランダムウォーク)は None を返す。"""

    @abstractmethod
    def simulate(
        self,
        futures: Mapping[str, pd.DataFrame],
        step_hook: StepHook | None = None,
    ) -> Mapping[str, xr.DataArray]:
        """未来の内生変数の経路を作る(7.4.4節)。

        すべてのシナリオで、パラメータの組と将来の誤差の組を共通にする(7.5節)。
        そのため、比べるシナリオは1回の呼び出しでまとめて渡す。

        呼ぶたびに同じ誤差を作る。組 s の誤差は、将来の誤差の種と s だけから作り(7.4.4節
        「乱数の種は組ごとに固定」)、それより前に行った処理(MCMC など)や、渡すシナリオの数・
        呼ぶ回数によらない。本体の予測(forecast)と感度分析(sensitivity)で同じ誤差を使うため。

        Args:
            futures: シナリオ名から、予測期間の外生変数(ダミー変数を含む)と処置変数の値への
                対応。値はモデルに入れる形。検証では実績を入れたものを1つだけ渡す。
                行(予測の対象の四半期)は、推定の期間の最後の期(起点)の次の期から切れ目なく
                続き、どのシナリオでも同じとする。合わなければ実装はエラーにする。値を使わない
                手法(ランダムウォーク)も、この行を予測の期間として使う。
            step_hook: 1期ごとに呼ぶ処理。手法によっては使わない(ランダムウォーク)。

        Returns:
            シナリオ名から内生変数の経路への対応。次元は ("draw", "period", "variable")、
            "variable" の並びは fit に渡した内生変数の順とする。値は中心化を戻した、
            モデルに入れる形(自然対数の100倍か水準)のまま返し、元の単位には戻さない。
        """

    @abstractmethod
    def to_dataset(self) -> xr.Dataset:
        """推定したものを、保存できる形にする。

        Forecaster.restore で simulate をやり直せるだけのもの(パラメータの組、中心化の平均、
        予測の起点までの最後の値、将来の誤差の種など)をすべて含める。Bayesian VAR では MCMC の
        結果を含む。

        感度分析で推定をやり直さずに予測だけをやり直すためのもので、使うのは Bayesian VAR だけ。
        ランダムウォークは検証で推定してすぐ予測するだけで、本体の予測と感度分析では使わないため、
        保存せずエラーにする。
        """

    def with_history(self, values: pd.DataFrame) -> "FittedModel":
        """予測の最初のラグに用いる過去の値の一部を差し替えた写しを返す。係数と将来の誤差は変えない。

        感度分析の「2026年度に科学技術振興費の補正予算があった場合」で、起点(2026Q2)の処置変数の値を
        替えるために用いる(5章の感度分析の4.)。推定はやり直さない。

        Args:
            values: 差し替える値。行は四半期、列は変数の名前。値はモデルに入れる形(中心化の前)。
                推定に用いたデータの最後の期のうちにない四半期や、ない変数があれば、実装はエラーにする。

        感度分析で使うのは Bayesian VAR だけのため、ほかの手法では NotImplementedError とする。
        """
        raise NotImplementedError(f"{type(self).__name__} は過去の値を差し替えられない")

    def decompose(
        self,
        futures: Mapping[str, pd.DataFrame],
        step_hook: StepHook | None = None,
    ) -> Mapping[str, xr.Dataset]:
        """将来の誤差を0にした予測の経路を求め、各期の変化を要因ごとに分ける(4章の5.「外れの要因の確かめ」、
        7.6節「VARだけの差が大きくなる理由の確かめ」、7.7節「シナリオの差の要因別分解」)。

        パラメータの組ごとに、誤差を0にした経路と、各期の前の期からの変化の要因ごとの内訳を計算し、
        組について平均する。要因の名前は FACTOR_* と、変数の名前を前に付けたもの(factor_name)。
        内訳の合計は、どの期・変数でも経路の前の期からの変化と一致する。

        simulate と同じく、シナリオはまとめて渡し、パラメータの組はシナリオ間で共通にする。step_hook を渡すと、
        各期の値を計算した後に simulate と同じ形で呼ぶ(誤差は0)。hook が書き換えた分は要因 FACTOR_STEP_HOOK に
        入れ、書き換えた値を次の期のラグにする。hook が何をするか(予算の制約など)は、ここでは知らない。

        Args:
            futures: シナリオ名から、予測期間の外生変数(ダミー変数を含む)と処置変数の値への対応
                (simulate の futures と同じ形)。
            step_hook: 1期ごとに呼ぶ処理。None なら呼ばず、要因 FACTOR_STEP_HOOK も置かない。

        Returns:
            シナリオ名から Dataset への対応。Dataset は start(variable。起点の値)、path(period × variable。
            誤差を0にした経路の組の平均)、contribution(period × variable × factor。各期の変化の要因ごとの内訳の
            組の平均)。値はモデルに入れる形(中心化を戻した、自然対数の100倍か水準)。

        検証で Bayesian VAR の外れを調べるため(4章の5.)と、本体の予測と感度分析の差を要因に分けるため
        (7.6節・7.7節)のもので、ほかの手法では NotImplementedError とする。
        """
        raise NotImplementedError(f"{type(self).__name__} は要因に分けられない")

    def history_terms(self, data: pd.DataFrame) -> xr.Dataset:
        """推定期間の各期の変化を、要因ごとの項に分ける(7.6節「VARだけの差が大きくなる理由の確かめ」)。

        係数は事後平均を使う。要因の名前と分け方は decompose と同じ(FACTOR_OWN_LAGS は自分のラグの項から
        前の期の値を引いたもの)。項の合計と change の差は、推定の誤差の事後平均に当たる。

        Args:
            data: 推定に用いたデータ(model.csv の形。中心化の前)。最後の期が推定に用いたデータと一致しないと
                エラーにする。

        Returns:
            Dataset。term(period × variable × factor。各期の項)、change(period × variable。実際の前の期からの
            変化)、treatment_value(period × treatment。処置変数のその期の値を中心化したもの)。
            値はモデルに入れる形(自然対数の100倍か水準)。

        Bayesian VAR の係数を調べるためのもので、ほかの手法では NotImplementedError とする。
        """
        raise NotImplementedError(f"{type(self).__name__} は要因に分けられない")

    def coefficient_summary(self) -> pd.DataFrame:
        """係数を、内生変数の式と要因(decompose と同じ名前。ダミー変数は除く)ごとにラグについて足し、
        組の分布を要約した表(4章の5.「外れの要因の確かめ」)。

        Returns:
            列は equation、factor、mean、q05、q95(組の平均と5%・95%点)。factor が FACTOR_OWN_LAGS の行は
            自分のラグの係数の和、FACTOR_LAGS の行はその変数のラグの係数の和(自分の式の行は置かない)。

        検証で Bayesian VAR の外れを調べるため(4章の5.)と、VARだけの差が大きくなる理由の確かめ(7.6節)のための
        もので、ほかの手法では NotImplementedError とする。
        """
        raise NotImplementedError(f"{type(self).__name__} は係数を持たない")


FACTOR_CONSTANT = "constant"
FACTOR_OWN_LAGS = "own_lags"
FACTOR_LAGS = "lags"
FACTOR_TREATMENT = "treatment"
FACTOR_EXOGENOUS = "exogenous"
FACTOR_DUMMIES = "dummies"
FACTOR_STEP_HOOK = "step_hook"
"""decompose の要因の名前。own_lags は自分のラグの項から前の期の値を引いたもの(平均へ戻す力など)。
lags・treatment・exogenous は変数ごとに分け、factor_name で変数の名前を後ろに付ける。dummies はダミー変数の合計。
step_hook は、decompose に渡した1期ごとの処理が値を書き換えた分(処理を渡したときだけ置く)。"""


def factor_name(kind: str, variable: str) -> str:
    """変数ごとに分ける要因の名前(例：exogenous:foreign_gdp)。"""
    return f"{kind}:{variable}"


class Forecaster(ABC):
    """予測の手法。実装は Bayesian VAR とランダムウォーク。

    MCMC の設定や乱数の種は、main.py が実装を作るときに渡す。将来の誤差の種は fit のときに
    FittedModel に持たせ、to_dataset で保存する。
    """

    @abstractmethod
    def fit(
        self,
        data: pd.DataFrame,
        specs: Sequence[VariableSpec],
        hyperparams: Hyperparams,
    ) -> FittedModel:
        """推定する。

        Args:
            data: 推定に用いる期間だけを切り出した、処理済みのデータ(モデルに入れる形)。
                尺度 σ_j と中心化の平均は、この期間のデータだけで中で計算する(7.3.1)。
            specs: data の列の性質。役割で内生変数・外生変数・処置変数に分ける。
            hyperparams: ハイパーパラメータ。手法によっては使わない(ランダムウォーク)。
        """

    @abstractmethod
    def restore(self, dataset: xr.Dataset) -> FittedModel:
        """FittedModel.to_dataset で保存したものから、推定を終えたモデルを作り直す。

        感度分析で、推定をやり直さずに予測だけをやり直すために用いる。将来の誤差の種は
        dataset に保存したものを使い、main.py が実装を作るときに渡した種は使わない。run_config の
        種を後から替えても、感度分析が本体と同じ誤差で予測するようにするため。

        to_dataset と同じく、使うのは Bayesian VAR だけ。ランダムウォークではエラーにする。
        """
