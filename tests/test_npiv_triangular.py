"""Nonparametric instrumental variables: sieve (``sp.iv.npiv``), control
function (``sp.npiv_cf``) and kernel with a uniform band
(``sp.kernel_iv``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import IdentificationFailure, MethodIncompatibility


def design(n, seed, h=np.sin):
    g = np.random.default_rng(seed)
    z, z2, x, v, e = g.normal(size=(5, n))
    d = z + 0.4 * z2 + 0.5 * x + v
    y = h(d) + 0.7 * x + 0.8 * v + 0.3 * e
    return pd.DataFrame({"y": y, "d": d, "z": z, "z2": z2, "x": x})


# -- sieve ------------------------------------------------------------------
def test_npiv_of_degree_one_is_two_stage_least_squares():
    df = design(400, 0)
    grid = np.array([-1.0, 0.0, 2.0])
    r = sp.iv.npiv("y", "d", ["z", "z2"], exog="x", data=df, k_d=1, k_z=1, d_grid=grid)
    m = sp.ivreg("y ~ x + (d ~ z + z2)", df, vce="hc0")
    at = np.column_stack([np.ones(3), grid, np.full(3, df.x.mean())])
    b = m.params[["Intercept", "d", "x"]].to_numpy()
    np.testing.assert_allclose(r.h_values, at @ b, rtol=1e-9)
    slope = (r.h_values[2] - r.h_values[1]) / 2
    assert slope == pytest.approx(m.params["d"], rel=1e-9)
    # the standard error of h(d1) - h(d0) is that of the slope
    s = r.extra["scale"]
    assert np.sqrt(r.extra["cov"][1, 1]) / s == pytest.approx(
        m.std_errors["d"], rel=1e-8
    )


def test_npiv_is_consistent_where_the_plug_in_regression_is_not():
    # h(d) = d^2 and D = Z + V with equal variances: the regression of Y on
    # (Dhat, Dhat^2) has the right slope in Dhat^2 but not the level, and for
    # h(d) = d^3 the coefficient of Dhat is off by 3 var(V).
    df = design(20000, 1, h=lambda d: d**3)
    g = np.array([-1.0, 1.0])
    r = sp.iv.npiv("y", "d", ["z", "z2"], exog="x", data=df, k_d=3, k_z=3, d_grid=g)
    rise = r.h_values[1] - r.h_values[0]
    assert rise == pytest.approx(2.0, abs=0.35)
    Z = df[["z", "z2", "x"]].assign(c=1.0)
    hat = Z @ np.linalg.lstsq(Z, df.d, rcond=None)[0]
    P = np.column_stack([np.ones(len(hat)), hat, hat**2, hat**3, df.x])
    b = np.linalg.lstsq(P, df.y, rcond=None)[0]
    plug_in = 2 * (b[1] + b[3])
    assert abs(plug_in - 2.0) > 2.0


def test_npiv_coverage_of_a_polynomial():
    g = np.array([-1.0, 0.5, 1.5])
    z = []
    for s in range(60):
        df = design(300, s, h=lambda d: d - 0.3 * d**2)
        r = sp.iv.npiv("y", "d", ["z", "z2"], exog="x", data=df, k_d=2, d_grid=g)
        z.append((r.h_values - (g - 0.3 * g**2 + 0.7 * df.x.mean())) / r.h_se)
    # binomial(180, .95): 4 standard errors
    assert np.mean(np.abs(z) < 1.96) > 0.885


def test_npiv_bases_span_and_constant():
    df = design(500, 3)
    g = np.linspace(-2, 2, 9)
    kw = dict(data=df, d_grid=g, k_d=3, k_z=3)
    a = sp.iv.npiv("y", "d", "z", basis="polynomial", **kw)
    b = sp.iv.npiv("y", "d", "z", basis="bspline", **kw)  # cubic, no knot
    np.testing.assert_allclose(a.h_values, b.h_values, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(a.h_se, b.h_se, rtol=1e-6)
    c = sp.iv.npiv("y", "d", "z", add_const=False, **kw)
    assert abs(c.h_values[4]) < 1e-12  # h(0) = 0


def test_npiv_identification_and_missing_values():
    df = design(200, 4)
    df["b"] = (df.z > 0) * 1.0
    with pytest.raises(IdentificationFailure, match="independent instrument"):
        sp.iv.npiv("y", "d", "b", data=df, k_d=2)
    assert sp.iv.npiv("y", "d", "b", data=df, k_d=1).n_obs == 200
    holes = df.copy()
    holes.loc[5, "z"] = np.nan
    a = sp.iv.npiv("y", "d", "z", data=holes, d_grid=[0.0, 1.0])
    b = sp.iv.npiv("y", "d", "z", data=df.drop(index=5), d_grid=[0.0, 1.0])
    np.testing.assert_allclose(a.h_values, b.h_values, rtol=1e-12)
    assert a.n_obs == 199 and len(a.residuals) == 199


# -- control function ---------------------------------------------------------
def test_npiv_cf_of_degree_one_is_two_stage_least_squares():
    df = design(400, 5)
    at = pd.DataFrame({"d": [0.0, 1.0], "x": [0.0, 0.0]})
    r = sp.npiv_cf(df, "y", "d", "z", exog="x", k_g=1, k_v=1, k_first=1, at=at)
    m = sp.ivreg("y ~ x + (d ~ z)", df, vce="hc0")
    e = r.estimate
    assert e.g[0] == pytest.approx(m.params["Intercept"], rel=1e-9)
    assert e.se[0] == pytest.approx(m.std_errors["Intercept"], rel=1e-8)
    assert e.dg_d[0] == pytest.approx(m.params["d"], rel=1e-9)
    assert e.se_d[0] == pytest.approx(m.std_errors["d"], rel=1e-8)


def test_npiv_cf_series_recovers_g_and_covers():
    at = pd.DataFrame({"d": [-1.0, 0.0, 1.0], "x": 0.0})
    z, reject = [], []
    for s in range(60):
        df = design(400, s)
        r = sp.npiv_cf(
            df, "y", "d", ["z", "z2"], exog="x", at=at, k_g=5, k_v=1, k_first=1
        )
        z.append((r.estimate.g - np.sin(at.d)) / r.estimate.se)
        reject.append(r.exogeneity["pvalue"] < 0.05)
    assert np.mean(np.abs(np.array(z)) < 1.96) > 0.87
    assert np.mean(reject) == 1.0


def test_npiv_cf_exogeneity_test_has_size():
    g = np.random.default_rng(7)
    p = []
    for _ in range(100):
        z, v, e = g.normal(size=(3, 200))
        df = pd.DataFrame({"z": z, "d": z + v, "y": np.sin(z + v) + e})
        p.append(
            sp.npiv_cf(df, "y", "d", "z", k_g=4, k_v=1, at=[0.0]).exogeneity["pvalue"]
        )
    assert np.mean(np.array(p) < 0.05) < 0.14  # 4 standard errors above 0.05


def test_npiv_cf_local_method_recovers_g():
    df = design(500, 8)
    at = pd.DataFrame({"d": [-1.0, 0.0, 1.0], "x": 0.0})
    r = sp.npiv_cf(df, "y", "d", "z", exog="x", method="local", at=at)
    assert np.abs(r.estimate.g - np.sin(at.d)).max() < 0.3
    assert r.control.shape == (500, 1)
    # the confounded regression is far off: E[y | d, x] has an extra 0.4 (d - ...)
    naive = sp.npiv_cf(
        df.assign(z=df.d + 1e-3 * df.z2), "y", "d", "z", exog="x", at=at, k_first=1
    )
    assert naive.first_stage.r_squared.iloc[0] > 0.99


def test_npiv_cf_two_endogenous_regressors():
    g = np.random.default_rng(9)
    z1, z2, v1, v2, e = g.normal(size=(5, 1500))
    df = pd.DataFrame({"z1": z1, "z2": z2, "d1": z1 + v1, "d2": z2 + v2})
    df["y"] = df.d1 * df.d2 + v1 - v2 + 0.3 * e
    at = pd.DataFrame({"d1": [1.0, -1.0], "d2": [1.0, 1.0]})
    r = sp.npiv_cf(df, "y", ["d1", "d2"], ["z1", "z2"], at=at, k_g=2, k_v=1)
    np.testing.assert_allclose(r.estimate.g, [1.0, -1.0], atol=0.25)
    np.testing.assert_allclose(r.estimate.dg_d1, [1.0, 1.0], atol=0.2)


def test_npiv_cf_errors():
    df = design(100, 10)
    with pytest.raises(IdentificationFailure, match="instruments for"):
        sp.npiv_cf(df, "y", ["d", "x"], "z")
    with pytest.raises(IdentificationFailure, match="exact function"):
        sp.npiv_cf(df.assign(q=2 * df.z), "y", "q", "z")
    with pytest.raises(MethodIncompatibility, match="at="):
        sp.npiv_cf(df, "y", "d", "z", exog="x", at=[0.0])
    with pytest.raises(MethodIncompatibility, match="different columns"):
        sp.npiv_cf(df, "y", "d", "d")


# -- kernel IV ----------------------------------------------------------------
def test_kernel_iv_with_exogenous_regressors_and_several_instruments():
    df = design(700, 11)
    grid = np.linspace(-1.5, 1.5, 7)
    r = sp.kernel_iv(
        df, "y", "d", ["z", "z2"], exog="x", grid=grid, bandwidth=0.35, n_boot=99
    )
    b, se = r.exog_coefficients.loc["x"]
    assert abs(b - 0.7) < 3 * se and 0.01 < se < 0.08
    truth = np.sin(grid) + 0.7 * df.x.mean()
    assert np.abs(r.h_hat - truth).max() < 0.3
    assert "x:" in r.summary()


def test_kernel_iv_band_covers():
    grid = np.linspace(-1.5, 1.5, 9)
    hit = []
    for s in range(60):
        g = np.random.default_rng(s)
        z, v, e = g.normal(size=(3, 300))
        df = pd.DataFrame({"z": z, "d": z + v, "y": np.sin(z + v) + 0.8 * v + 0.4 * e})
        r = sp.kernel_iv(df, "y", "d", "z", grid=grid, n_boot=99, bandwidth=0.3)
        hit.append(np.all((r.ci_low <= np.sin(grid)) & (np.sin(grid) <= r.ci_high)))
    # 0.71 with the band of the second stage alone (400 observations)
    assert np.mean(hit) > 0.8


def test_kernel_iv_errors():
    df = design(100, 12)
    with pytest.raises(MethodIncompatibility, match="different columns"):
        sp.kernel_iv(df, "y", "d", ["z", "d"])
    with pytest.raises(IdentificationFailure, match="collinear"):
        sp.kernel_iv(df.assign(x2=df.x), "y", "d", "z", exog=["x", "x2"])
