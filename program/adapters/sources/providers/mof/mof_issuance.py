"""財務省「国債発行計画」の国債発行予定額(Research-Spec.md 8章の16.)。

平均利率の置き換わりの速さ φ(仕様書6.5.3節)の分子に用いる、借換債の発行額を読む。2026年度の値と、式の再現の
確かめに用いる2021〜2025年度の値は、どれも各年度の最終の版(補正後など)とする。PDF は版ごとにファイル名が
違うため、URL がそのまま版になる。

- fy2021〜fy2026：各年度の最終の版の国債発行予定額の PDF(1ページ)。根拠として残すだけで、load では読まない。
  2023年度の最終の版(12月変更後)は、令和6年度の当初の PDF の中の列にある。
- refunding：6つの PDF から借換債の額を手で書き写した CSV。列は fiscal_year・refunding(億円)・source(どの
  PDF のどの列か)。

load は refunding を、全年度(2021〜2026年度)・元の単位(億円)のまま返す。研究で用いる年度に切るのは使う側。
"""

import pandas as pd

from ...base import FileSource, Manual, RemotePdf

BASE_URL = "https://www.mof.go.jp/jgbs/issuance_plan"
PLANS = {
    "fy2021": ("fy2021/issuanceplan211126.pdf", "令和3年度補正後", ("令和３年度国債発行予定額", "令和３年度補正後")),
    "fy2022": ("fy2022/issuanceplan221108.pdf", "令和4年度2次補正後", ("令和４年度国債発行予定額", "２次補正後")),
    "fy2023": ("fy2024/issuanceplan231222.pdf", "令和5年度12月変更後", ("令和６年度国債発行予定額", "12月変更後")),
    "fy2024": ("fy2024/issuanceplan241129.pdf", "令和6年度補正後", ("令和６年度補正後",)),
    "fy2025": ("fy2025/issuanceplan251128.pdf", "令和7年度補正後", ("令和７年度補正後",)),
    "fy2026": ("fy2026/issuanceplan260603.pdf", "令和8年度補正後", ("令和８年度補正後",)),
}
"""key → (BASE_URL からの場所, 版, 版を確かめる本文の文言)。数字の全角・半角は PDF の本文のとおり。
2023年度の最終の版は令和6年度の当初の PDF の中の列にあるため、令和6年度の表題で確かめる。"""
HISTORY_URL = f"{BASE_URL}/history.htm"
"""過去の国債発行計画の一覧のページ(手で置く CSV がないときに示す)。"""
REFUNDING = "refunding"
COLUMNS = ["fiscal_year", "refunding", "source"]
FIRST = pd.Period("2021", "Y")
LAST = pd.Period("2026", "Y")


class MofIssuanceFormatError(ValueError):
    """手で置いた CSV が、想定した形になっていない。"""


class MofIssuanceSource(FileSource):
    """国債発行計画の借換債。"""

    name = "mof_issuance"
    items = {
        **{
            key: RemotePdf(
                file=place.split("/")[-1], url=f"{BASE_URL}/{place}", version=version, markers=markers
            )
            for key, (place, version, markers) in PLANS.items()
        },
        REFUNDING: Manual(file="refunding.csv", url=HISTORY_URL, version="各年度の最終の版"),
    }

    def load(self, key: str) -> pd.DataFrame:
        """手で書き写した CSV を読む。

        Returns:
            行は年度の PeriodIndex(freq="Y")で2021〜2026年度。列は 借換債(億円の float)と source(文字列)。

        Raises:
            ValueError: key が refunding でない(PDF は読まない)。
            MofIssuanceFormatError: 列の見出しが想定と食い違う、年度が数値でない・途切れている・最初と最後の
                年度が2021・2026年度でない、額が空か数値でない、source が空の場合。
        """
        if key != REFUNDING:
            raise ValueError(f"{self.name} の {key} は根拠として残す PDF で、load では読まない。")
        path = self.path(key)
        return parse(path, f"{path}")


def parse(path, where: str) -> pd.DataFrame:
    """書き写した CSV から、借換債の表を作る。"""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(raw.columns) != COLUMNS:
        raise MofIssuanceFormatError(f"{where} の列の見出しが {list(raw.columns)} で、{COLUMNS} でない。")

    years: list[pd.Period] = []
    amounts: list[float] = []
    sources: list[str] = []
    for index, row in raw.iterrows():
        line = index + 2  # 見出しの行と、1から数える分
        text = row["fiscal_year"].strip()
        if not text.isdigit():
            raise MofIssuanceFormatError(f"{where} の {line} 行目の年度「{text}」が数値でない。")
        period = pd.Period(text, "Y")
        if years and period != years[-1] + 1:
            raise MofIssuanceFormatError(f"{where} の年度が途切れている({years[-1]} の次が {period})。")
        try:
            amounts.append(float(row["refunding"]))
        except ValueError:
            raise MofIssuanceFormatError(
                f"{where} の {period} 年度の借換債「{row['refunding']}」が空か数値でない。"
            ) from None
        if not row["source"].strip():
            raise MofIssuanceFormatError(f"{where} の {period} 年度の source が空。")
        years.append(period)
        sources.append(row["source"].strip())

    if not years or (years[0], years[-1]) != (FIRST, LAST):
        span = f"{years[0]}〜{years[-1]}" if years else "なし"
        raise MofIssuanceFormatError(f"{where} の年度({span})が {FIRST}〜{LAST} でない。")
    return pd.DataFrame({"借換債": amounts, "source": sources}, index=pd.PeriodIndex(years, freq="Y"))
