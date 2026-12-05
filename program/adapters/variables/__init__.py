"""変数のプラグイン(README 3章 adapters/variables/)。役割ごとにフォルダを分ける。

registered() が、preprocess などに渡すプラグインの一覧を返す。変数を足す・削るときは、
プラグインのファイルと、この一覧だけを直す。並びは Research-Spec.md 6.1節の変数一覧の順とし、
処理済みのデータの列もこの順に並ぶ。
"""

from adapters.variables.endogenous.boj_share import BojShare
from adapters.variables.endogenous.cpi import Cpi
from adapters.variables.endogenous.debt import Debt
from adapters.variables.endogenous.gdp_deflator import GdpDeflator
from adapters.variables.endogenous.jgb10y import Jgb10y
from adapters.variables.endogenous.neer import Neer
from adapters.variables.endogenous.policy_rate import PolicyRate
from adapters.variables.endogenous.real_gdp import RealGdp
from adapters.variables.endogenous.strategic_capex import StrategicCapex
from adapters.variables.exogenous.foreign_gdp import ForeignGdp
from adapters.variables.exogenous.oil import Oil
from adapters.variables.exogenous.ust10y import Ust10y
from adapters.variables.treatment.industry_spending import IndustrySpending
from adapters.variables.treatment.public_investment import PublicInvestment
from application.ports import VariablePlugin


def registered() -> list[VariablePlugin]:
    """登録したプラグイン(6.1節の順)。"""
    return [
        RealGdp(),
        Jgb10y(),
        Debt(),
        StrategicCapex(),
        BojShare(),
        PolicyRate(),
        Cpi(),
        GdpDeflator(),
        Neer(),
        Ust10y(),
        Oil(),
        ForeignGdp(),
        IndustrySpending(),
        PublicInvestment(),
    ]
