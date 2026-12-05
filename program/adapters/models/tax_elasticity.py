"""税収弾性値の推定に用いる最小二乗法(Research-Spec.md 7.6節)。

statsmodels の OLS を通す。標準誤差は、誤差の分散が一定であるとした通常のもの(statsmodels の既定)とし、
分散の不均一や自己相関に頑健な標準誤差は用いない(観測数が30と少ないため。仕様書7.6節)。
どの説明変数を置くか(定数、名目GDPの伸び、ダミー変数)は application の scenarios が決める。
"""

import pandas as pd
import statsmodels.api as sm

from application.scenarios import Regression


def ols(y: pd.Series, x: pd.DataFrame) -> Regression:
    """y を x の列に最小二乗法で回帰する。定数は足さないため、要るなら x の列に入れておく。

    Args:
        y: 被説明変数。索引は x と同じ。
        x: 説明変数(列ごとに1つ)。

    Raises:
        ValueError: 索引が y と x で違う、欠けた値がある、観測数が係数の数以下の場合。
    """
    if not y.index.equals(x.index):
        raise ValueError("被説明変数と説明変数の索引が違う")
    if y.isna().any() or x.isna().any().any():
        raise ValueError("被説明変数か説明変数に欠けた値がある")
    if len(y) <= x.shape[1]:
        raise ValueError(f"観測数({len(y)})が係数の数({x.shape[1]})以下で、標準誤差を求められない")
    result = sm.OLS(y.astype(float), x.astype(float)).fit()
    names = list(x.columns)
    coefficients = pd.DataFrame(
        {"coef": result.params, "se": result.bse, "t": result.tvalues, "p": result.pvalues}
    ).loc[names]
    return Regression(
        coefficients=coefficients,
        covariance=result.cov_params().loc[names, names],
        nobs=int(result.nobs),
        df_resid=int(result.df_resid),
        r_squared=float(result.rsquared),
        residuals=pd.Series(result.resid, index=y.index, name="residual"),
    )
