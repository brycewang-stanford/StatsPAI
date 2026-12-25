"""``sp.npregress(gradient_bandwidth="cv")`` against Stata 18 ``npregress
kernel`` (``_fixtures/_generate_option_values_np_Stata.do``), and the variance
types and the base variable of ``sp.single_index``."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import statspai as sp
from statspai.nonparametric import npregress as module
from statspai.nonparametric.single_index import _index_covariance

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "option_values_np_Stata.csv", sep="|", encoding="utf-8")


@pytest.mark.parametrize("x", [["a"], ["a", "b"]])
def test_gradient_cross_validation(monkeypatch, x):
    """The criterion is Stata's, to rounding. Its search ends where the
    criterion is ten times ours (one regressor), or 0.7% above it (two)."""
    data = pd.read_csv(FIX / "np_kernel_data.csv")
    ref = STATA[STATA["tag"].str.startswith("ab") == (len(x) == 2)]
    seen = {}
    search = module._search_gradient

    def spy(lp, cubic, bw, q):
        seen["at"] = lambda h: module.gradient_criterion(lp, cubic, np.asarray(h))
        return search(lp, cubic, bw, q)

    monkeypatch.setattr(module, "_search_gradient", spy)
    fit = sp.npregress(
        data,
        "y",
        x,
        kernel="gaussian",
        bandwidth=ref["mean"].tolist(),
        gradient_bandwidth="cv",
    )
    theirs = seen["at"](ref["effect"])
    # Stata lists the criterion with a minus sign
    assert theirs == pytest.approx(-ref["criterion"].iloc[0], rel=1e-9)
    ours = seen["at"](fit.gradient_bandwidths)
    assert ours < theirs * (0.1 if len(x) == 1 else 0.995)
    # a minimum: no lower value nearby
    for step in (0.97, 1.03):
        assert seen["at"](fit.gradient_bandwidths * step) >= ours * (1 - 1e-6)


def test_index_variance_types():
    """The covariance is that of least squares on the projected regressors."""
    rng = np.random.default_rng(3)
    n = 90
    Z, slope, u = rng.normal(size=(n, 2)), 1 + rng.uniform(size=n), rng.normal(size=n)
    W = rng.uniform(size=(n, n))
    W /= W.sum(axis=1, keepdims=True)
    code = np.repeat(np.arange(18), 5)
    R = slope[:, None] * (Z - W @ Z)
    b = np.linalg.lstsq(R, u, rcond=None)[0]
    e = u - R @ b
    ols = sm.OLS(u, R).fit()

    def ours(vce, groups=None):
        return _index_covariance(Z, slope, W, np.zeros(n), e, False, vce, groups)

    np.testing.assert_allclose(
        ours("robust"), ols.get_robustcov_results("HC0").cov_params(), rtol=1e-10
    )
    np.testing.assert_allclose(
        ours("nonrobust"), ols.cov_params() * (n - 2) / n, rtol=1e-10
    )
    plain = ols.get_robustcov_results("cluster", groups=code, use_correction=False)
    np.testing.assert_allclose(
        ours("cluster", code), plain.cov_params() * 18 / 17, rtol=1e-10
    )


def test_another_base_variable():
    """With the bandwidth searched too, dividing by another coefficient is the
    same index in other units."""
    data = pd.read_csv(FIX / "np_semi_data.csv")
    x = ["a", "b", "w"]
    one = sp.single_index(data, "s", x)
    b = one.params.reindex(x).fillna(1.0)
    two = sp.single_index(data, "s", x, base="b")
    c = two.params.reindex(x).fillna(1.0)
    assert list(two.params.index) == ["a", "w"]
    np.testing.assert_allclose(c, b / b["b"], rtol=1e-5)
    for key in ("Criterion", "R-squared"):
        assert two.diagnostics[key] == pytest.approx(one.diagnostics[key], rel=1e-8)
    h = one.diagnostics["Bandwidth"] / b["b"]
    assert two.diagnostics["Bandwidth"] == pytest.approx(h, rel=1e-5)


def test_rule_of_thumb_of_a_higher_order_kernel():
    data = pd.read_csv(FIX / "np_kernel_data.csv")
    fit = sp.npregress(data, "y", ["a", "u"], unordered="u", bandwidth="rot", order=4)
    n, q1, q3 = len(data), *np.percentile(data["a"], [25, 75])
    spread = min(data["a"].std(), (q3 - q1) / 1.349)
    want = [1.06 * spread * n ** (-1 / 9), n ** (-2 / 9)]
    np.testing.assert_allclose(fit.bandwidths, want, rtol=1e-12)
