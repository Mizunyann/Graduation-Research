"""内閣府「国民の安心・安全と持続的な成長に向けた総合経済対策」(Research-Spec.md 8章の20.)。

シナリオBの上乗せ分から差し引く、AI・半導体産業基盤強化フレームの額と年数(仕様書5章の上乗せ分の作り方の5.)を
読む。版は2024年11月22日の閣議決定に固定する。

- taisaku：総合経済対策の本文の PDF。根拠として残すだけで、load では読まない。
- framework：本文の PDF から手で書き写した CSV(形は adapters/sources/framework_csv.py)。額は別紙1(PDF の65ページ、冊子の
  59ページ)の「全体として10兆円以上のＡＩ・半導体分野への公的支援」、年数は本文(PDF の39ページ、冊子の
  33ページ)の「2030年度までの７年間」による。
"""

import pandas as pd

from ... import framework_csv
from ...base import FileSource, Manual, RemotePdf

VERSION = "2024年11月22日閣議決定"
URL = "https://www5.cao.go.jp/keizai1/keizaitaisaku/2024/1122_taisaku.pdf"
FRAMEWORK = "framework"


class CaoTaisakuSource(FileSource):
    """総合経済対策の、AI・半導体産業基盤強化フレームの額と年数。"""

    name = "cao_taisaku"
    items = {
        "taisaku": RemotePdf(
            file="1122_taisaku.pdf", url=URL, version=VERSION, markers=("令和６年11月22日閣議決定",)
        ),
        FRAMEWORK: Manual(file="framework.csv", url=URL, version=VERSION),
    }

    def load(self, key: str) -> pd.DataFrame:
        """手で書き写した CSV を読む。

        Returns:
            1行の表(列は framework_csv.COLUMNS)。

        Raises:
            ValueError: key が framework でない(PDF は読まない)。
            framework_csv.FrameworkFormatError: CSV が想定した形になっていない場合。
        """
        if key != FRAMEWORK:
            raise ValueError(f"{self.name} の {key} は根拠として残す PDF で、load では読まない。")
        path = self.path(key)
        return framework_csv.parse(path, f"{path}")
