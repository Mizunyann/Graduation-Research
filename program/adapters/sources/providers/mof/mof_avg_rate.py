"""財務省「普通国債の利率加重平均の各年ごとの推移(昭和50年度末以降)」(Research-Spec.md 8章の5.)。

ネットの利払い費の①aに用いる平均利率(仕様書6.5.3節)の出発点(2025年度末)と、式の再現の確かめに用いる
年度末の値を読む。PDF は毎年同じ URL のまま新しい年度末が足されるため、版は令和7(2025)年度末までの版に
固定する。

- zandaka05：PDF(1ページ)。根拠として残すだけで、load では読まない。
- rate：PDF の全年度(1975〜2025年度末)の値を、手で書き写した CSV。列は fiscal_year と rate(%)。

load は rate を、全年度・元の単位(%)のまま返す。研究で用いる年度に切る、100で割るのは使う側で行う。
"""

import pandas as pd

from ...base import FileSource, Manual, RemotePdf

VERSION = "令和7年度末まで"
URL = "https://www.mof.go.jp/jgbs/reference/appendix/zandaka05.pdf"
RATE = "rate"
COLUMNS = ["fiscal_year", "rate"]
LAST = pd.Period("2025", "Y")


class MofAvgRateFormatError(ValueError):
    """手で置いた CSV が、想定した形になっていない。"""


class MofAvgRateSource(FileSource):
    """普通国債の利率加重平均。"""

    name = "mof_avg_rate"
    items = {
        # 毎年度末の行が足されて URL のまま差し替わるため、次の年度の行があれば後の版とみなす
        "zandaka05": RemotePdf(
            file="zandaka05.pdf",
            url=URL,
            version=VERSION,
            markers=("令和7年度末FY2025",),
            later_markers=("FY2026",),
        ),
        RATE: Manual(file="rate.csv", url=URL, version=VERSION),
    }

    def load(self, key: str) -> pd.DataFrame:
        """手で書き写した CSV を読む。

        Returns:
            行は年度の PeriodIndex(freq="Y")で、最後の年度は2025年度。列は rate、値は年度末の % の float。

        Raises:
            ValueError: key が rate でない(PDF は読まない)。
            MofAvgRateFormatError: 列の見出しが想定と食い違う、年度が数値でない・途切れている・最後の年度が
                2025年度でない、利率が空か数値でない場合。
        """
        if key != RATE:
            raise ValueError(f"{self.name} の {key} は根拠として残す PDF で、load では読まない。")
        path = self.path(key)
        return parse(path, f"{path}")


def parse(path, where: str) -> pd.DataFrame:
    """書き写した CSV から、年度末の利率加重平均の表を作る。"""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != COLUMNS:
        raise MofAvgRateFormatError(f"{where} の列の見出しが {list(raw.columns)} で、{COLUMNS} でない。")

    years: list[pd.Period] = []
    rates: list[float] = []
    for index, row in raw.iterrows():
        line = index + 2  # 見出しの行と、1から数える分
        text = row["fiscal_year"].strip()
        if not text.isdigit():
            raise MofAvgRateFormatError(f"{where} の {line} 行目の年度「{text}」が数値でない。")
        period = pd.Period(text, "Y")
        if years and period != years[-1] + 1:
            raise MofAvgRateFormatError(f"{where} の年度が途切れている({years[-1]} の次が {period})。")
        try:
            rates.append(float(row["rate"]))
        except ValueError:
            raise MofAvgRateFormatError(
                f"{where} の {period} 年度の利率「{row['rate']}」が空か数値でない。"
            ) from None
        years.append(period)

    if not years or years[-1] != LAST:
        raise MofAvgRateFormatError(
            f"{where} の最後の年度が {years[-1] if years else None} で、版({VERSION})の {LAST} でない。"
        )
    return pd.DataFrame({RATE: rates}, index=pd.PeriodIndex(years, freq="Y"))
