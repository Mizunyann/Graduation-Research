"""データ・記述統計・推定および予測の結果の可視化をする共通部品(README 3章 adapters/plots/)。

グラフの日本語表示に IPAexゴシック(post_create.sh でインストール)を用いる。plots/ の部品を
import すれば必ずこの設定が効くように、パッケージの読み込み時に設定する。
"""

import matplotlib

matplotlib.rcParams["font.family"] = "IPAexGothic"
