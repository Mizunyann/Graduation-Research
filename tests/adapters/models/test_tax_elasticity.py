"""税収弾性値の推定に用いる最小二乗法(adapters/models/tax_elasticity.py)のテスト。"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from adapters.models.tax_elasticity import ols


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"const": 1.0, "a": rng.standard_normal(30), "b": rng.standard_normal(30)})
    y = 0.5 + 1.2 * x["a"] - 0.4 * x["b"] + 0.1 * rng.standard_normal(30)
    return y, x


def test_matches_textbook_formulas(data):
    """係数・標準誤差(誤差の分散が一定とした通常のもの)・t 値・p 値・決定係数が教科書の式と一致する。"""
    y, x = data
    result = ols(y, x)
    X, Y = x.to_numpy(), y.to_numpy()
    beta = np.linalg.solve(X.T @ X, X.T @ Y)
    resid = Y - X @ beta
    df = len(Y) - X.shape[1]
    cov = (resid @ resid / df) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(result.coefficients["coef"], beta)
    np.testing.assert_allclose(result.coefficients["se"], se)
    np.testing.assert_allclose(result.coefficients["t"], beta / se)
    np.testing.assert_allclose(result.coefficients["p"], 2 * stats.t.sf(np.abs(beta / se), df))
    np.testing.assert_allclose(result.covariance.to_numpy(), cov)
    assert (result.nobs, result.df_resid) == (30, 27)
    np.testing.assert_allclose(result.residuals, resid)
    assert result.residuals.index.equals(y.index)
    total = ((Y - Y.mean()) ** 2).sum()
    assert result.r_squared == pytest.approx(1 - resid @ resid / total)


def test_keeps_column_order(data):
    y, x = data
    x = x[["b", "const", "a"]]
    result = ols(y, x)
    assert list(result.coefficients.index) == ["b", "const", "a"]
    assert list(result.covariance.index) == list(result.covariance.columns) == ["b", "const", "a"]


def test_rejects_bad_inputs(data):
    y, x = data
    with pytest.raises(ValueError, match="索引"):
        ols(y.iloc[1:], x)
    with pytest.raises(ValueError, match="欠けた値"):
        ols(y.where(y.index != 3), x)
    with pytest.raises(ValueError, match="観測数"):
        ols(y.iloc[:3], x.iloc[:3])
