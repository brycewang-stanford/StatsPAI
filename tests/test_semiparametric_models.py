"""Partially linear, single-index, additive and smooth-coefficient models.

Every estimator is checked against its definition solved another way, and
for recovery of a known function.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
    StatsPAIError,
)


def local(x0, x, h, degree):
    """Rows of the local polynomial smoother, one point at a time."""
    rows = []
    for p in np.atleast_1d(x0):
        Z = np.vander(x - p, degree + 1, increasing=True)
        k = norm.pdf((x - p) / h)
        rows.append(np.linalg.solve(Z.T @ (k[:, None] * Z), Z.T * k)[0])
    return np.array(rows)


@pytest.fixture(scope="module")
def data():
    g = np.random.default_rng(0)
    n = 150
    d = pd.DataFrame({"x": g.normal(size=n), "z": g.uniform(0, 3, n)})
    d["w"] = d.z**2 / 3 + g.normal(size=n)
    d["c"] = g.integers(0, 3, n)
    d["g"] = np.repeat(np.arange(30), 5)
    d["y"] = d.x - 0.5 * d.w + np.sin(2 * d.z) + 0.3 * g.normal(size=n)
    d["s"] = np.tanh(d.x + 0.7 * d.w) + 0.2 * g.normal(size=n)
    d["a"] = 2 + np.sin(d.x) + d.z**2 / 3 + 0.2 * g.normal(size=n)
    d["v"] = np.sin(d.z) + d.z * d.x + 0.2 * g.normal(size=n)
    return d


# -- partially linear --------------------------------------------------------
@pytest.mark.parametrize("degree", [0, 1])
def test_semipar_is_ols_on_the_residuals(data, degree):
    h = 0.4
    S = local(data.z, data.z.to_numpy(), h, degree)
    M = np.eye(150) - S
    X = M @ data[["x", "w"]].to_numpy()
    b = np.linalg.lstsq(X, M @ data.y, rcond=None)[0]
    r = sp.semipar(data, "y", ["x", "w"], "z", bandwidth=h, degree=degree)
    np.testing.assert_allclose(r.params, b, rtol=1e-10)
    np.testing.assert_allclose(
        r.g, S @ (data.y - data[["x", "w"]] @ b), rtol=1e-8, atol=1e-10
    )


def test_semipar_recovers_the_truth(data):
    r = sp.semipar(data, "y", ["x", "w"], "z")
    z = (r.params - [1, -0.5]) / r.std_errors
    assert np.abs(z).max() < 3
    c = r.curve()
    want = np.sin(2 * c["z"])
    assert np.corrcoef(c["g"], want)[0, 1] > 0.97
    np.testing.assert_allclose(r.predict(data), r.predict(), rtol=1e-8)


def test_semipar_cluster_and_categorical(data):
    one = sp.semipar(data, "y", ["x", "w"], "z", bandwidth=0.4, vce="robust")
    two = sp.semipar(data, "y", ["x", "w"], "z", bandwidth=0.4, cluster="g")
    np.testing.assert_allclose(one.params, two.params, rtol=1e-12)
    assert not np.allclose(one.std_errors, two.std_errors, rtol=1e-3)
    shifted = data.assign(y=data.y + np.array([0.0, 2.0, -1.0])[data.c])
    r = sp.semipar(
        shifted, "y", ["x", "w"], ["z", "c"], unordered=["c"], bandwidth=[0.4, 0.0]
    )
    assert np.abs((r.params - [1, -0.5]) / r.std_errors).max() < 3.5


def test_semipar_plugs_into_the_specification_test(data):
    m = sp.semipar(data, "y", ["x", "w"], "z", bandwidth=0.35)
    assert sp.npspec_test(null=m, n_boot=99).pvalue > 0.05
    bad = sp.semipar(data, "v", ["x"], "z", bandwidth=0.35)
    assert sp.npspec_test(null=bad, n_boot=99).pvalue <= 0.05


def test_semipar_errors(data):
    with pytest.raises(StatsPAIError):  # a function of z is not identified
        sp.semipar(data.assign(q=data.z * 2), "y", ["q"], "z", bandwidth=0.3)
    with pytest.raises(MethodIncompatibility):
        sp.semipar(data, "y", ["x"], "z", bandwidth="silverman")
    with pytest.raises(StatsPAIError):
        sp.semipar(data, "y", ["x"], "nope")


# -- single index -------------------------------------------------------------
def test_single_index_minimises_the_leave_one_out_error(data):
    r = sp.single_index(data, "s", ["x", "w"], n_starts=2)
    y = data.s.to_numpy()

    def loss(b, h):
        v = (data.x + b * data.w).to_numpy()
        k = norm.pdf((v[:, None] - v) / h)
        np.fill_diagonal(k, 0)
        return np.mean((y - k @ y / k.sum(axis=1)) ** 2)

    b, h = float(r.params.iloc[0]), r.bandwidth
    best = loss(b, h)
    assert r.diagnostics["Criterion"] == pytest.approx(best, rel=1e-10)
    for db, f in ((0.01, 1), (-0.01, 1), (0, 1.02), (0, 0.98)):
        assert loss(b + db, h * f) >= best
    assert abs(b - 0.7) < 4 * r.std_errors.iloc[0]


def test_single_index_is_invariant_to_units_and_base(data):
    a = sp.single_index(data, "s", ["x", "w"], n_starts=2)
    d = data.assign(w=100 * data.w)
    b = sp.single_index(d, "s", ["x", "w"], n_starts=2)
    assert b.params.iloc[0] * 100 == pytest.approx(a.params.iloc[0], rel=1e-5)
    c = sp.single_index(data, "s", ["x", "w"], base="w", n_starts=2)
    assert 1 / c.params.iloc[0] == pytest.approx(a.params.iloc[0], rel=1e-4)
    np.testing.assert_allclose(
        a.average_derivatives[["x", "w"]], c.average_derivatives[["x", "w"]], rtol=1e-3
    )


def test_klein_spady_matches_a_logit_design():
    g = np.random.default_rng(2)
    d = pd.DataFrame(g.normal(size=(400, 2)), columns=["a", "b"])
    d["k"] = (d.a + d.b + 0.6 * g.logistic(size=400) > 0).astype(int)
    r = sp.single_index(d, "k", ["a", "b"], method="klein-spady", n_starts=2)
    assert abs(r.params.iloc[0] - 1) < 3 * r.std_errors.iloc[0]
    p = r.predict()
    assert p.min() >= 0 and p.max() <= 1
    with pytest.raises(MethodIncompatibility):
        sp.single_index(d, "a", ["a", "b"], method="klein-spady")


def test_single_index_errors(data):
    with pytest.raises(StatsPAIError):
        sp.single_index(data, "s", ["x"])
    with pytest.raises((IdentificationFailure, MethodIncompatibility)):
        sp.single_index(data.assign(x2=2 * data.x), "s", ["x", "x2"])


# -- additive -----------------------------------------------------------------
def test_backfitting_solves_the_normal_equations(data):
    n, h = 150, (0.5, 0.4)
    C = np.eye(n) - 1 / n
    S1 = C @ local(data.x, data.x.to_numpy(), h[0], 1)
    S2 = C @ local(data.z, data.z.to_numpy(), h[1], 1)
    e = (data.a - data.a.mean()).to_numpy()
    f = np.linalg.solve(
        np.block([[np.eye(n), S1], [S2, np.eye(n)]]), np.r_[S1 @ e, S2 @ e]
    )
    r = sp.npadditive(data, "a", ["x", "z"], bandwidth=list(h))
    np.testing.assert_allclose(r.components["x"], f[:n], atol=1e-8)
    np.testing.assert_allclose(r.components["z"], f[n:], atol=1e-8)
    np.testing.assert_allclose(r.fitted, data.a.mean() + f[:n] + f[n:], atol=1e-8)


def test_marginal_integration_is_the_average_of_the_joint_fit(data):
    d = data.iloc[:50]
    h, first = (0.6, 0.5), (0.9, 0.8)
    r = sp.npadditive(
        d,
        "a",
        ["x", "z"],
        method="integration",
        bandwidth=list(h),
        bandwidth_first=list(first),
    )
    x, z, y = d.x.to_numpy(), d.z.to_numpy(), d.a.to_numpy()

    def joint(x0, z0):
        Z = np.column_stack([np.ones(50), x - x0, z - z0])
        k = norm.pdf((x - x0) / h[0]) * norm.pdf((z - z0) / first[1])
        return np.linalg.solve(Z.T @ (k[:, None] * Z), Z.T @ (k * y))[0]

    f = np.array([np.mean([joint(a, b) for b in z]) for a in x])
    np.testing.assert_allclose(r.components["x"], f - f.mean(), atol=1e-8)


@pytest.mark.parametrize("method", ["backfitting", "two-step"])
def test_additive_components_recover_the_truth(data, method):
    r = sp.npadditive(data, "a", ["x", "z"], method=method)
    for v, f in (("x", np.sin(data.x)), ("z", data.z**2 / 3)):
        assert np.corrcoef(r.components[v], f)[0, 1] > 0.97
        assert abs(r.components[v].mean()) < 1e-10
        assert np.mean(np.abs(r.components[v] - (f - f.mean()))) < 0.08
        assert 0.01 < r.component_se[v].median() < 0.08
    np.testing.assert_allclose(r.predict(data), r.fitted, atol=1e-8)


def test_additive_categorical_and_errors(data):
    d = data.assign(a=data.a + np.array([0.0, 1.0, 3.0])[data.c])
    r = sp.npadditive(d, "a", ["x", "z", "c"], unordered=["c"], bandwidth="rot")
    m = r.components["c"].groupby(d.c).first()
    np.testing.assert_allclose(m.diff().dropna(), [1, 2], atol=0.15)
    with pytest.raises(MethodIncompatibility):
        sp.npadditive(data, "a", ["x"])
    with pytest.raises(MethodIncompatibility):
        sp.npadditive(d, "a", ["x", "c"], unordered=["c"], method="two-step")


# -- smooth coefficients -------------------------------------------------------
@pytest.mark.parametrize("degree", [0, 1])
def test_smooth_coefficients_are_weighted_least_squares(data, degree):
    r = sp.smooth_coef(data, "v", "x", "z", bandwidth=0.4, degree=degree)
    i = 11
    dz = (data.z - data.z[i]).to_numpy()
    X = np.column_stack([np.ones(150), data.x])
    Z = np.column_stack([X, X * dz[:, None]]) if degree else X
    k = norm.pdf(dz / 0.4)
    rows = np.linalg.solve(Z.T @ (k[:, None] * Z), Z.T * k)[:2]
    np.testing.assert_allclose(r.coefficients.iloc[i], rows @ data.v, rtol=1e-10)
    loo = r.residuals / (1 - r._local.fit(r._bw)[1])
    se = np.sqrt(rows**2 @ loo**2)
    np.testing.assert_allclose(r.coefficient_se.iloc[i], se, rtol=1e-10)


def test_smooth_coefficient_criterion_is_leave_one_out(data):
    d = data.iloc[:60].reset_index(drop=True)
    r = sp.smooth_coef(d, "v", "x", "z", degree=1)
    h = r.bandwidths["z"]
    loo = [
        d.v[i]
        - sp.smooth_coef(d.drop(index=i), "v", "x", "z", bandwidth=h, degree=1).predict(
            d.loc[[i]]
        )[0]
        for i in range(0, 60, 7)
    ]
    H = sp.smooth_coef(d, "v", "x", "z", bandwidth=h, degree=1)
    _, lev, g = H._local.fit(H._bw)
    short = ((d.v - g) / (1 - lev))[::7]
    np.testing.assert_allclose(loo, short, rtol=1e-8)
    assert r.criterion == pytest.approx(np.mean(((d.v - g) / (1 - lev)) ** 2))


def test_smooth_coefficients_recover_the_truth(data):
    r = sp.smooth_coef(data, "v", "x", "z", degree=1)
    at = pd.DataFrame({"z": [0.5, 1.5, 2.5]})
    np.testing.assert_allclose(r.curve("x", at)["b"], at.z, atol=0.15)
    np.testing.assert_allclose(r.curve("Intercept", at)["b"], np.sin(at.z), atol=0.15)
    # x'b(z) with constant b nests the linear model: reject it here
    t = sp.npspec_test(data, "v ~ x + z", alternative=r, method="ullah", n_boot=99)
    assert t.pvalue == pytest.approx(0.01)


def test_smooth_coefficient_missing_index_and_errors(data):
    d = data[["v", "x", "z"]].copy()
    d.index = [f"r{i}" for i in range(150)]
    d.loc["r3", "x"] = np.nan
    r = sp.smooth_coef(d, "v", "x", "z", bandwidth=0.4)
    assert r.nobs == 149 and "r3" not in r.coefficients.index
    with pytest.raises(DataInsufficient):
        sp.smooth_coef(d, "v", "x", "z", bandwidth=1e-4, kernel="epan")
    with pytest.raises(MethodIncompatibility):
        sp.smooth_coef(d, "v", ["x", "v"], "z")
