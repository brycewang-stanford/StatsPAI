"""sp.cointreg: exact algebra of the long-run covariance, sampling
behaviour on a known cointegrating vector, refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries.cointreg import _long_run


def _system(rng, n):
    e = rng.normal(size=(n + 1, 2)) @ np.array([[1.0, 0.6], [0.0, 0.8]])
    u = e[1:, 0] + 0.6 * e[:-1, 0]
    x = np.cumsum(e[1:, 1])
    return pd.DataFrame({"y": 1.0 + 2.0 * x + u, "x": x})


def test_prewhitened_covariance_is_that_of_the_fitted_var():
    """kernel='none', prewhite=1: the long-run matrices must be the sums of
    the autocovariances ``A^j G0`` implied by the fitted VAR(1)."""
    rng = np.random.default_rng(0)
    A = np.array([[0.5, 0.2], [-0.1, 0.3]])
    v = np.zeros((4000, 2))
    for t in range(1, len(v)):
        v[t] = A @ v[t - 1] + rng.normal(size=2)
    _, one, omega, _ = _long_run(v, "none", "nwfixed", 1)
    Z = np.column_stack([v[:-1], np.ones(len(v) - 1)])
    B = np.linalg.lstsq(Z, v[1:], rcond=None)[0]
    e, F = v[1:] - Z @ B, B[:2].T
    G0 = v.T @ v / len(v)
    total, Gj = np.zeros((2, 2)), G0.copy()
    for _ in range(200):  # strict one-sided sum of E v_t v_{t-j}' = F^j G0
        Gj = F @ Gj
        total += Gj
    R = np.linalg.inv(np.eye(2) - F)
    np.testing.assert_allclose(omega, R @ (e.T @ e / len(v)) @ R.T, rtol=1e-10)
    # one side, lag 0 included, is the two-sided matrix less the other side
    np.testing.assert_allclose(one, omega - total, rtol=1e-10)
    # which is the sum over that side, up to the sampling difference between
    # G0 and the stationary covariance of the fitted VAR
    np.testing.assert_allclose(one, total.T + G0, atol=5e-3)


def test_prewhitened_one_sided_sum_is_free_of_the_drift():
    """A drift of the regressor is a mean of ``v``; the long-run matrices are
    about the deviations from it. For white noise they are its covariance."""
    v = np.random.default_rng(1).normal(size=(4000, 2)) + [0.0, 5.0]
    one = _long_run(v, "none", "nwfixed", 1)[1]
    # G0 + (sum of the other lags) would have 1 + 25 here
    assert abs(one[1, 1] - 1.0) < 0.5


@pytest.mark.parametrize("method", ["fmols", "ccr", "dols"])
def test_estimators_remove_the_bias_of_ols(method):
    """y = 1 + 2 x + u with u correlated with the innovations of x. OLS is
    biased at order 1/T and its t ratio is off; the three estimators are
    centred and their z statistics have about unit variance."""
    rng = np.random.default_rng(3)
    ols, est, z = [], [], []
    for _ in range(150):
        d = _system(rng, 150)
        m = sp.cointreg(d, "y", "x", method=method)
        X = np.column_stack([np.ones(len(d)), d["x"]])
        ols.append(np.linalg.lstsq(X, d["y"], rcond=None)[0][1] - 2.0)
        est.append(m.params["x"] - 2.0)
        z.append(est[-1] / m.std_errors["x"])
    assert np.mean(ols) > 4 * np.std(ols) / np.sqrt(150)  # clearly biased
    assert abs(np.mean(est)) < 0.5 * np.mean(ols)
    assert abs(np.mean(z)) < 0.35
    assert 0.75 < np.std(z) < 1.45


def test_dols_is_ols_with_leads_and_lags():
    d = _system(np.random.default_rng(1), 120)
    m = sp.cointreg(d, "y", "x", method="dols", leads=1, lags=2, vce="ols")
    dx = d["x"].diff()
    W = pd.DataFrame(
        {"y": d["y"], "x": d["x"], "f": dx.shift(-1), "c": dx}
        | {f"l{j}": dx.shift(j) for j in (1, 2)}
    ).dropna()
    r = sp.regress("y ~ x + f + c + l1 + l2", data=W)
    assert m.params["x"] == pytest.approx(r.params["x"], rel=1e-10)
    assert m.std_errors["x"] == pytest.approx(r.std_errors["x"], rel=1e-10)


def test_lead_lag_selection_minimises_the_criterion():
    d = _system(np.random.default_rng(2), 100)
    m = sp.cointreg(d, "y", "x", method="dols", leads="bic", max_order=2)
    dx, T = d["x"].diff(), None
    best = {}
    for p in range(3):
        for q in range(3):
            W = {f"d{j}": dx.shift(j) for j in range(-p, q + 1)}
            W = pd.DataFrame({"c": 1.0, "x": d["x"], **W}).iloc[3:98]
            y = d["y"].iloc[3:98]
            e = y - W @ np.linalg.lstsq(W, y, rcond=None)[0]
            T = len(y)
            best[p, q] = T * np.log(e @ e / T) + np.log(T) * W.shape[1]
    assert (m.model_info["leads"], m.model_info["lags"]) == min(best, key=best.get)


def test_scale_and_order_invariance():
    d = _system(np.random.default_rng(5), 120)
    d["t"] = np.arange(len(d))
    a = sp.cointreg(d, "y", "x")
    b = sp.cointreg(d.sample(frac=1, random_state=0), "y", "x", time="t")
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    c = sp.cointreg(d.assign(y=100 * d.y), "y", "x")
    np.testing.assert_allclose(c.params, 100 * a.params, rtol=1e-9)
    np.testing.assert_allclose(c.std_errors, 100 * a.std_errors, rtol=1e-9)


@pytest.mark.parametrize(
    "kw",
    [
        dict(method="ols"),
        dict(kernel="box"),
        dict(bandwidth=-1),
        dict(bandwidth="best"),
        dict(trend="quadratic"),
        dict(method="dols", leads=-1),
        dict(prewhite=-1),
    ],
)
def test_refusals(kw):
    d = _system(np.random.default_rng(6), 60)
    with pytest.raises(MethodIncompatibility, match="cointreg"):
        sp.cointreg(d, "y", "x", **kw)
