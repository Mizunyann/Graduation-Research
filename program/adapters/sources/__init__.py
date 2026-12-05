"""データの取得先(README 3章 adapters/sources/)。

registered() が、fetch と preprocess に渡す取得先の一覧を返す。取得先を足す・削るときは、
providers/ のファイルと、この一覧だけを直す。並びは fetch で取得する順になる。
API キーは自分で読まず、main.py から引数で受け取る(.env を読むのは main.py だけとする)。
"""

from pathlib import Path

from adapters.sources.providers.boj.boj import BojSource
from adapters.sources.providers.cao.cao_shisan import CaoShisanSource
from adapters.sources.providers.cao.cao_taisaku import CaoTaisakuSource
from adapters.sources.providers.cao.esri_annual import EsriAnnualSource
from adapters.sources.providers.cao.esri_qe import EsriQeSource
from adapters.sources.providers.cas.cas_gx import CasGxSource
from adapters.sources.providers.cas.roadmap import RoadmapSource
from adapters.sources.providers.estat.estat_cpi import EstatCpiSource
from adapters.sources.providers.estat.estat_hojin import EstatHojinSource
from adapters.sources.providers.mof.customs import CustomsSource
from adapters.sources.providers.mof.mof_avg_rate import MofAvgRateSource
from adapters.sources.providers.mof.mof_budget import MofBudgetSource
from adapters.sources.providers.mof.mof_filp import MofFilpSource
from adapters.sources.providers.mof.mof_fiscal_stats import MofFiscalStatsSource
from adapters.sources.providers.mof.mof_fx_fund import MofFxFundSource
from adapters.sources.providers.mof.mof_fx_reserves import MofFxReservesSource
from adapters.sources.providers.mof.mof_issuance import MofIssuanceSource
from adapters.sources.providers.mof.mof_jgb_by_rate import MofJgbByRateSource
from adapters.sources.providers.mof.mof_jgb_rates import MofJgbRatesSource
from adapters.sources.providers.mof.mof_tax import MofTaxSource
from adapters.sources.providers.mof.mof_yearbook import MofYearbookSource
from adapters.sources.providers.overseas.cbo import CboSource
from adapters.sources.providers.overseas.dgbas import DgbasSource
from adapters.sources.providers.overseas.dosm import DosmSource
from adapters.sources.providers.overseas.eurostat import EurostatSource
from adapters.sources.providers.overseas.frb_h15 import FrbH15Source
from adapters.sources.providers.overseas.imf_qnea import ImfQneaSource
from adapters.sources.providers.overseas.imf_weo import ImfWeoSource
from adapters.sources.providers.overseas.singstat import SingstatSource
from adapters.sources.providers.overseas.oecd_qna import OecdQnaSource
from application.ports import DataSource


def registered(raw_dir: Path, *, estat_app_id: str | None) -> list[DataSource]:
    """登録した取得先。

    Args:
        raw_dir: data/raw/ の場所。取得先ごとに、この下のディレクトリにファイルを置く。
        estat_app_id: e-Stat のアプリケーションID。なければ、e-Stat から取得するときにエラーになる。
    """
    return [
        BojSource(raw_dir),
        EsriQeSource(raw_dir),
        EstatCpiSource(raw_dir),
        EstatHojinSource(raw_dir, app_id=estat_app_id),
        MofJgbRatesSource(raw_dir),
        FrbH15Source(raw_dir),
        CustomsSource(raw_dir),
        OecdQnaSource(raw_dir),
        EurostatSource(raw_dir),
        ImfQneaSource(raw_dir),
        DgbasSource(raw_dir),
        DosmSource(raw_dir),
        SingstatSource(raw_dir),
        ImfWeoSource(raw_dir),
        CboSource(raw_dir),
        EsriAnnualSource(raw_dir),
        MofFiscalStatsSource(raw_dir),
        MofBudgetSource(raw_dir),
        CaoShisanSource(raw_dir),
        RoadmapSource(raw_dir),
        CasGxSource(raw_dir),
        CaoTaisakuSource(raw_dir),
        MofTaxSource(raw_dir),
        MofAvgRateSource(raw_dir),
        MofYearbookSource(raw_dir),
        MofJgbByRateSource(raw_dir),
        MofIssuanceSource(raw_dir),
        MofFilpSource(raw_dir),
        MofFxReservesSource(raw_dir),
        MofFxFundSource(raw_dir),
    ]
