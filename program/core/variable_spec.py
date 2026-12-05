"""変数の性質の宣言(Research-Spec.md 3章「季節調整」、6.1節)。

変数のプラグイン(adapters/variables/)とダミー変数の一覧は、この VariableSpec で
変数の性質を宣言する。application は宣言だけを見て、全変数に同じ処理を当てる。
未来の値の与え方は role から決まるため、ここでは宣言しない。
"""

from dataclasses import dataclass
from enum import Enum


class Role(Enum):
    """モデルの中での変数の役割(6.1節、7.1.2節)。"""

    ENDOGENOUS = "内生変数"  # 未来の値はモデルが予測する
    EXOGENOUS = "外生変数"  # 未来の値は両シナリオで共通(ダミー変数を含む)
    TREATMENT = "処置変数"  # 未来の値はシナリオごとに入力する


class Form(Enum):
    """モデルに入れる形(6.1節)。"""

    LOG100 = "自然対数の100倍"
    LEVEL = "水準"
    BINARY = "0/1"  # ダミー変数


class Seasonal(Enum):
    """季節調整の区分(3章「季節調整」)。"""

    PUBLISHED = "公表されている季節調整済みの系列を用いる"
    X13 = "自分でかける(X-13ARIMA-SEATS)"
    QS_TEST = "QS検定(有意水準5%)で季節による動きがあるときだけかける"
    COMPONENTS = "構成要素ごとに季節調整済み(公表値か自分でかけた値)"  # 海外の実質GDP(6.3節)
    NONE = "かけない"


QS_SIGNIFICANCE = 0.05
"""QS_TEST の変数で季節調整をかけるかを決める有意水準(3章「検定による判定」)。

判定を誤ったときの害が向きによって違うため、1%よりゆるい5%にして、迷う場合はかける側に倒す。
判定には、X-13ARIMA-SEATS の QS検定のうち原系列・全期間の p 値を用いる。
"""


@dataclass(frozen=True)
class VariableSpec:
    """1つの変数の性質。

    Attributes:
        name: 英字の識別子。処理済みのデータ(CSV)の列名に用いる。
        label: 日本語の名前。図表に用いる。
        role: モデルの中での役割。
        form: モデルに入れる形。
        seasonal: 季節調整の区分。
        unit: 元の水準の単位(「兆円」「%」など)。処理済みのデータ(levels.csv)の値の単位で、
            図の軸と、事後計算で単位がそろっているかの確認に用いる。ダミー変数は「なし」とする。
        is_target: 目的変数(実質GDP・10年物国債の金利・債務残高)かどうか。
            検証でハイパーパラメータを選ぶ点数は、目的変数だけで計算する(4章の4.)。
        plot_label: 図の枠の題として label を改行する位置を決めたもの(改行は "\n")。省略すると、
            描画の部品が規則で折り返す(adapters/plots/timeseries.py)。規則では意味の切れ目で
            切れない名前だけに書く。改行を除くと label と一致しなければならない。
    """

    name: str
    label: str
    role: Role
    form: Form
    seasonal: Seasonal
    unit: str
    is_target: bool = False
    plot_label: str | None = None

    def __post_init__(self) -> None:
        if self.plot_label is not None and self.plot_label.replace("\n", "") != self.label:
            raise ValueError(f"{self.name}: plot_label は、改行を除くと label と一致させる")
        if self.is_target and self.role is not Role.ENDOGENOUS:
            raise ValueError(f"{self.name}: 目的変数は内生変数に限る")
        if self.form is Form.BINARY:
            if self.role is not Role.EXOGENOUS:
                raise ValueError(f"{self.name}: ダミー変数は外生変数に限る")
            if self.seasonal is not Seasonal.NONE:
                raise ValueError(f"{self.name}: ダミー変数には季節調整をかけない")

    @property
    def is_dummy(self) -> bool:
        """ダミー変数かどうか。モデルは z_t と d_t を分けて扱う(7.1.1節)。"""
        return self.form is Form.BINARY
