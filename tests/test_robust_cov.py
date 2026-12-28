"""Robust covariance and the skew-t distribution: exact optima by brute
force, breakdown, consistency, equivariance and errors."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats

from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from statspai.multivariate import robust_cov, skew_t, skew_t_fit

METHODS = ("mcd", "mve", "ogk", "s", "mm", "m", "sde")


@pytest.fixture(scope="module")
def clean():
    L = np.array([[1.0, 0, 0], [0.5, 1, 0], [-0.3, 0.2, 0.8]])
    return np.random.default_rng(0).normal(size=(400, 3)) @ L.T + [1, 2, 3]


def test_mcd_subset_is_the_global_minimum():
    x = np.random.default_rng(1).normal(size=(13, 2))
    x[:3] += 6
    fit = robust_cov(x, "mcd")
    h = fit.h
    dets = {
        rows: np.linalg.det(np.cov(x[list(rows)].T, bias=True))
        for rows in combinations(range(13), h)
    }
    best = min(dets, key=dets.get)
    assert (
        tuple(np.flatnonzero(np.asarray(fit.best_subset))) == best
        or tuple(np.sort(np.asarray(fit.best_subset))) == best
    )


def _smallest_ellipse(points):
    """Log volume of the minimum-volume ellipse: the D-optimal design dual."""
    n, p = points.shape
    Q = np.column_stack([points, np.ones(n)])

    def neg(v):
        w = np.exp(v - v.max())
        w = w / w.sum()
        return -np.linalg.slogdet(Q.T @ (Q * w[:, None]))[1]

    best = optimize.minimize(
        neg, np.zeros(n), method="BFGS", options={"gtol": 1e-8}
    ).fun
    return 0.5 * (-best + p * np.log(p))


def test_mve_has_the_smallest_volume():
    x = np.random.default_rng(2).normal(size=(10, 2))
    fit = robust_cov(x, "mve")
    # any subset's ellipse is at least as large
    rng = np.random.default_rng(3)
    subsets = list(combinations(range(10), fit.h))
    for k in rng.choice(len(subsets), size=20, replace=False):
        assert fit.objective <= _smallest_ellipse(x[list(subsets[k])]) + 1e-5


@pytest.mark.parametrize("method", METHODS + ("t",))
def test_consistent_at_the_normal_distribution(clean, method):
    if method == "t":
        fit = robust_cov(clean, "t", dof=1e6)
        np.testing.assert_allclose(fit["cov"], np.cov(clean.T, bias=True), rtol=1e-3)
        return
    fit = robust_cov(clean, method)
    S = np.array([[1, 0.5, -0.3], [0.5, 1.25, 0.05], [-0.3, 0.05, 0.77]])
    # n = 400: standard errors of about 0.1 for the variances
    np.testing.assert_allclose(fit.center, [1, 2, 3], atol=0.25)
    np.testing.assert_allclose(fit["cov"], S, atol=0.4)


@pytest.mark.parametrize("method", METHODS)
def test_a_third_of_outliers_does_not_move_it(clean, method):
    x = clean[:150].copy()
    x[:45] = np.random.default_rng(5).normal(size=(45, 3)) * 0.3 + [12, -10, 15]
    good = np.cov(clean[45:150].T)
    fit = robust_cov(x, method)
    assert np.abs(np.asarray(fit.center) - [1, 2, 3]).max() < 0.9
    # The Huber-type weights of "sde" fall as 1 / r^2, so far outliers keep a
    # bounded influence on the covariance; Stata robmv sd shows the same.
    bound = 3.0 if method == "sde" else 2.5
    assert np.abs(np.asarray(fit["cov"]) - good).max() < bound
    assert np.asarray(fit.outliers)[:45].all()
    assert np.abs(np.cov(x.T) - good).max() > 20


@pytest.mark.parametrize("method", ["mcd", "mve", "s", "mm", "m", "t"])
def test_affine_equivariance(clean, method):
    x = clean[:80]
    A, b = np.array([[2.0, 1, 0], [0, -1, 0.5], [0.3, 0, 1.5]]), [5.0, 0, -2]
    a, t = robust_cov(x, method), robust_cov(x @ A.T + b, method)
    np.testing.assert_allclose(t.center, A @ np.asarray(a.center) + b, rtol=1e-5)
    np.testing.assert_allclose(t["cov"], A @ np.asarray(a["cov"]) @ A.T, rtol=1e-4)
    np.testing.assert_allclose(t.distances, a.distances, rtol=1e-4)


def test_s_estimate_satisfies_its_constraint(clean):
    """The mean of rho(d / c) equals its normal expectation b and the
    determinant is stationary."""
    fit = robust_cov(clean, "s")
    d = np.asarray(fit.distances)
    c = optimize.brentq(
        lambda c: np.mean(
            np.minimum(d / c, 1) ** 2 * 3
            - np.minimum(d / c, 1) ** 4 * 3
            + np.minimum(d / c, 1) ** 6
        )
        - 0.5,
        0.5,
        50,
    )
    chi = stats.chi(3)
    want = optimize.brentq(
        lambda c: chi.expect(
            lambda r: 3 * np.minimum(r / c, 1) ** 2
            - 3 * np.minimum(r / c, 1) ** 4
            + np.minimum(r / c, 1) ** 6
        )
        - 0.5,
        0.5,
        20,
    )
    assert c == pytest.approx(want, rel=1e-6)
    # weighted mean equation at the solution
    w = np.where(d < want, (1 - (d / want) ** 2) ** 2, 0)
    np.testing.assert_allclose(
        w @ (clean - np.asarray(fit.center)) / w.sum(), 0, atol=1e-6
    )


def test_labels_index_and_seed(clean):
    df = pd.DataFrame(clean[:60], columns=list("xyz"), index=np.arange(60) + 100)
    fit = robust_cov(df, "mcd", seed=1)
    assert list(fit.center.index) == list("xyz")
    assert list(fit.distances.index) == list(df.index)
    again = robust_cov(df, "mcd", seed=1)
    np.testing.assert_array_equal(fit["cov"], again["cov"])


def test_robust_cov_errors(clean):
    with pytest.raises(MethodIncompatibility):
        robust_cov(clean, "ledoit")
    with pytest.raises(MethodIncompatibility):
        robust_cov(clean, coverage=0.3)
    with pytest.raises(DataInsufficient):
        robust_cov(clean[:4])
    bad = clean.copy()
    bad[2, 1] = np.nan
    with pytest.raises(DataInsufficient):
        robust_cov(bad)
    flat = np.column_stack([clean, clean[:, 0] + clean[:, 1]])
    with pytest.raises((IdentificationFailure, DataInsufficient)):
        robust_cov(flat)


# ------------------------------------------------------------------ skew-t

XI, OMEGA, ALPHA = [0.1, -0.2], [[1, 0.4], [0.4, 2]], [1.5, -0.8]


def test_skew_t_density_integrates_and_matches_its_margin():
    law = skew_t(XI, OMEGA, ALPHA, 5)
    margin = law.affine([1.0, 0.0])
    for a in (-1.0, 0.5, 3.0):
        got = integrate.quad(lambda v: law.pdf([a, v]), -80, 80, limit=300)[0]
        assert got == pytest.approx(float(margin.pdf(a)), rel=1e-6)


def test_skew_t_moments_and_draws():
    law = skew_t(XI, OMEGA, ALPHA, 8)
    x = law.rvs(200000, seed=1)
    se = np.sqrt(np.diag(law.cov()) / 200000)
    assert np.all(np.abs(x.mean(axis=0) - law.mean()) < 4 * se)
    np.testing.assert_allclose(np.cov(x.T), law.cov(), atol=0.04)
    p = law.affine([0.3, 0.7])
    assert np.mean(x @ [0.3, 0.7] < p.ppf(0.05)) == pytest.approx(0.05, abs=0.002)
    assert p.cdf(p.ppf(0.2)) == pytest.approx(0.2, abs=1e-10)
    assert p.mean()[0] == pytest.approx(law.mean() @ [0.3, 0.7])


def test_skew_t_special_cases():
    x = np.array([[0.0, 1.0], [2.0, -1.0]])
    t = stats.multivariate_t(XI, OMEGA, df=4)
    np.testing.assert_allclose(skew_t(XI, OMEGA, 0.0, 4).pdf(x), t.pdf(x))
    one = skew_t(0.0, 1.0, 3.0)
    np.testing.assert_allclose(one.pdf([-1, 0.5]), stats.skewnorm(3).pdf([-1, 0.5]))
    np.testing.assert_allclose(one.cdf([-1, 0.5]), stats.skewnorm(3).cdf([-1, 0.5]))


@pytest.mark.parametrize("dof", [0.03, 0.1, 0.2, 0.5, 3, 300])
def test_skew_t_probabilities_at_any_dof(dof):
    """Up to 1.61 the distribution function was off by 2.5e-5 at dof = 0.2 and
    failed at 0.1: half of the normal probabilities at tiny chi scales had
    the wrong sign test, and the chi quantile underflowed."""
    from scipy import integrate

    x = np.array([-1e6, -3.0, -0.1, 0.0, 0.5, 50.0, 1e5])
    symmetric = skew_t(0.0, 1.0, 0.0, dof).cdf(x)
    np.testing.assert_allclose(symmetric, stats.t(dof).cdf(x), rtol=0, atol=1e-12)
    # slanted: the integral of the density between two points
    one = skew_t(0.0, 1.0, 2.0, dof)
    area = integrate.quad(one.pdf, -3.0, 0.5, epsabs=1e-13, epsrel=1e-13, points=[0])
    assert one.cdf(0.5) - one.cdf(-3.0) == pytest.approx(area[0], abs=1e-12)
    if dof < 0.1:  # a two-dimensional probability takes seconds there
        return
    # two dimensions: the quadrant probability does not depend on dof, and a
    # limit far out gives the margin
    rho = 0.5
    law = skew_t([0, 0], [[1, rho], [rho, 1]], 0.0, dof)
    quadrant = 0.25 + np.arcsin(rho) / (2 * np.pi)
    assert law.cdf([0.0, 0.0]) == pytest.approx(quadrant, abs=1e-12)
    slanted = skew_t([0, 0], [[1, rho], [rho, 1]], [2, -1], dof)
    margin = slanted.affine([1, 0]).cdf(0.7)
    assert slanted.cdf([0.7, np.inf]) == pytest.approx(margin, abs=1e-12)
    assert slanted.cdf([0.7, 1e250]) == pytest.approx(margin, abs=1e-12)


def test_skew_t_fit_recovers_truth():
    truth = np.array([0.1, -0.2, 1, 0.4, 2, 1.5, -0.8, 5])
    x = skew_t(XI, OMEGA, ALPHA, 5).rvs(500, seed=4)
    fit = skew_t_fit(pd.DataFrame(x, columns=["a", "b"]))
    assert fit.converged
    assert np.all(np.abs(fit.coef["estimate"] - truth) < 3.5 * fit.coef["se"])
    law = skew_t(XI, OMEGA, ALPHA, 5)
    gain = 2 * (fit.loglik - law.logpdf(x).sum())
    assert 0 <= gain < stats.chi2.ppf(0.999, 8)
    held = skew_t_fit(x, dof=5)
    assert 0 <= 2 * (fit.loglik - held.loglik) < stats.chi2.ppf(0.999, 1)
    assert fit.model.logpdf(x).sum() == pytest.approx(fit.loglik)


def test_skew_t_fit_does_not_depend_on_units():
    x = skew_t(XI, OMEGA, ALPHA, 5).rvs(200, seed=4)
    fit, other = skew_t_fit(x, dof=5), skew_t_fit(100 * x + 3, dof=5)
    np.testing.assert_allclose(other.slant, fit.slant, rtol=1e-4)
    np.testing.assert_allclose(other["scale"], 1e4 * fit["scale"], rtol=1e-4)


def test_symmetric_fit_is_the_t_scatter():
    x = np.random.default_rng(6).standard_t(5, size=(300, 2))
    fit = skew_t_fit(x, "t", dof=5)
    same = robust_cov(x, "t", dof=5)
    np.testing.assert_allclose(fit.location, same.center, atol=1e-6)
    np.testing.assert_allclose(fit["scale"], same["cov"], rtol=1e-5)


def test_skew_t_errors():
    with pytest.raises(MethodIncompatibility):
        skew_t([0, 0], [[1, 2], [2, 1]])
    with pytest.raises(MethodIncompatibility):
        skew_t([0, 0], np.eye(2), slant=[1, 2, 3])
    with pytest.raises(MethodIncompatibility):
        skew_t([0, 0], np.eye(2)).ppf(0.5)
    x = np.random.default_rng(0).normal(size=(50, 2))
    with pytest.raises(DataInsufficient):
        skew_t_fit(x[:7])
    with pytest.raises(DataInsufficient):
        skew_t_fit(np.column_stack([x, x[:, 0]]))
    with pytest.raises(MethodIncompatibility):
        skew_t_fit(x, "skew_normal", dof=4)
