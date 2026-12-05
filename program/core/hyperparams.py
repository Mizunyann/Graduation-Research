"""ハイパーパラメータの候補と固定値(Research-Spec.md 4章の4.、7.3.6節)。

検証で選ぶのは p, q_g, λ, θ の4つで、それ以外は固定する。どれも仕様書で決めて替えない値で
あるため、run_config/ ではなくここに置く。ここには候補の組の作り方だけを置く。候補の点数の式は
core の metrics に置き、候補を比べて選ぶ手順は application の validate が受け持つ。
"""

from dataclasses import dataclass
from itertools import product

# ---------------------------------------------------------------------------
# 検証で選ぶハイパーパラメータ
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Hyperparams:
    """検証で選ぶハイパーパラメータの1つの組。

    Attributes:
        p: 内生変数のラグ次数。
        q_g: 処置変数のラグ次数。0 ならその期だけに効く(B_0 のみ)。
        lam: 事前分布全体の強さ λ。小さいほど係数を強く縮める(7.3.2)。
        theta: 他の変数のラグを追加で縮める度合い θ(0<θ<1。7.3.2 の3.)。
    """

    p: int
    q_g: int
    lam: float
    theta: float

    def __post_init__(self) -> None:
        if self.p < 1:
            raise ValueError(f"p は1以上とする: {self.p}")
        if self.q_g < 0:
            raise ValueError(f"q_g は0以上とする: {self.q_g}")
        if self.lam <= 0:
            raise ValueError(f"λ は正とする: {self.lam}")
        if not 0 < self.theta < 1:
            raise ValueError(f"θ は 0<θ<1 とする: {self.theta}")


P_CANDIDATES = (1, 2, 4)
Q_G_CANDIDATES = (0, 2, 4)
LAMBDA_CANDIDATES = (0.05, 0.1, 0.2, 0.4)
THETA_CANDIDATES = (0.25, 0.5, 0.75)

STAGE1_LAMBDA = 0.2
"""1段階目で固定する λ。Litterman (1986) が最もよい結果を得た値。"""

STAGE1_THETA = 0.25
"""1段階目で固定する θ。候補のうち Litterman (1986) の θ=0.2 に最も近い値。"""


def stage1_candidates() -> tuple[Hyperparams, ...]:
    """1段階目の候補。λ と θ を固定して、p と q_g の9通りを比べる(4章の4.)。"""
    return tuple(
        Hyperparams(p, q_g, STAGE1_LAMBDA, STAGE1_THETA)
        for p, q_g in product(P_CANDIDATES, Q_G_CANDIDATES)
    )


def stage2_candidates(stage1_choice: Hyperparams) -> tuple[Hyperparams, ...]:
    """2段階目の候補。1段階目で選んだ p と q_g に固定して、λ と θ の12通りを比べる。

    12通りのうち1通り(λ=0.2, θ=0.25)は1段階目の候補と同じだが、仕様どおり12通りを返す。
    推定をやり直さずに1段階目の結果を使うかどうかは、validate が決める。
    """
    return tuple(
        Hyperparams(stage1_choice.p, stage1_choice.q_g, lam, theta)
        for lam, theta in product(LAMBDA_CANDIDATES, THETA_CANDIDATES)
    )


# ---------------------------------------------------------------------------
# 固定するハイパーパラメータ(7.3.6節)
# ---------------------------------------------------------------------------

EXOGENOUS_LAG = 1
"""外生変数(ダミー変数以外)のラグ次数 q_z(7.1.1節)。"""

DUMMY_LAG = 2
"""ダミー変数のラグ次数 q_d(7.1.1節)。出来事の四半期からこの期数後までの係数を推定する。"""

WIDE_PRIOR_SCALE = 100.0
"""定数項 c とダミー変数の係数 D_i の事前分布の標準偏差を、σ_j の何倍にするか(7.3.4)。"""

ERROR_SCALE_PRIOR_SCALE = 2.0
"""誤差の大きさ τ_j の半正規分布の標準偏差を、σ_j の何倍にするか(7.3.5)。"""

LKJ_ETA = 2.0
"""誤差どうしの相関行列 Ω の LKJ 分布の η(7.3.5)。"""

# 遠いラグの縮め方(A_i は λ/i、B_i と C_i は λ/(i+1))も固定するが、値ではなく式の形であるため、
# 事前分布を組み立てる adapters/models/ の Bayesian VAR に書く。
