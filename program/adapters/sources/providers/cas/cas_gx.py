"""内閣官房「GX実現に向けた基本方針 ～今後10年を見据えたロードマップ～」(Research-Spec.md 8章の19.)。

シナリオBの上乗せ分から差し引く、GX経済移行債の額と年数(仕様書5章の上乗せ分の作り方の5.)を読む。
版は2023年2月10日の閣議決定に固定する。

- kihon：基本方針の本文の PDF。根拠として残すだけで、load では読まない。
- framework：本文の PDF の16ページ(冊子の15ページ)の「20兆円規模の『GX経済移行債』を、来年度以降10年間、…
  発行していく」から手で書き写した CSV(形は adapters/sources/framework_csv.py)。
"""

import pandas as pd

from ... import framework_csv
from ...base import FileSource, Manual, RemotePdf

VERSION = "2023年2月10日閣議決定"
URL = "https://www.cas.go.jp/jp/seisaku/gx_jikkou_kaigi/pdf/kihon.pdf"
FRAMEWORK = "framework"


class CasGxSource(FileSource):
    """GX実現に向けた基本方針の、GX経済移行債の額と年数。"""

    name = "cas_gx"
    items = {
        "kihon": RemotePdf(
            file="kihon.pdf", url=URL, version=VERSION, markers=("GX実現に向けた基本方針", "令和５年２月")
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
