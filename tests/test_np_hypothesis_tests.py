"""Kernel-based tests: equality, normality, independence, symmetry, number of
modes, functional form, significance, homoskedasticity.

The statistics are checked against their definitions written as double or
quadruple sums or integrals; size and power against known designs.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

K = norm.pdf


@pytest.fixture(scope="module")
def xy():
    g = np.random.default_rng(0)
    return g.normal(size=40), g.normal(0.4, 1.3, 30)


@pytest.fixture(scope="module")
def reg():
    g = np.random.default_rng(1)
    d = pd.DataFrame(g.normal(size=(90, 2)), columns=["a", "b"])
    d["lin"] = 1 + d.a + 0.5 * d.b + 0.5 * g.normal(size=90)
    d["curved"] = d.a**2 + 0.5 * g.normal(size=90)
    d["irrelevant"] = np.sin(d.a) + 0.5 * g.normal(size=90)
    d["het"] = d.a + np.abs(d.a) * g.normal(size=90)
    return d


# -- densities -----------------------------------------------------------
def test_equality_statistic_is_the_double_sum(xy):
    x, y = xy
    h = 0.5

    def mean_off(a, b, same):
        k = K((a[:, None] - b[None]) / h) / h
        if same:
            np.fill_diagonal(k, 0.0)
            return k.sum() / (len(a) * (len(a) - 1))
        return k.mean()

    raw = mean_off(x, x, True) + mean_off(y, y, True) - 2 * mean_off(x, y, False)
    r = sp.npdeneq_test(x, y, bandwidth=h, n_boot=19)
    assert r.raw == pytest.approx(raw, rel=1e-12)


def test_equality_is_symmetric_and_has_power(xy):
    x, y = xy
    a = sp.npdeneq_test(x, y, bandwidth=0.5, n_boot=19)
    b = sp.npdeneq_test(y, x, bandwidth=0.5, n_boot=19)
    assert a.statistic == pytest.approx(b.statistic, rel=1e-12)
    far = sp.npdeneq_test(x, y + 2.0, n_boot=99)
    assert far.pvalue == pytest.approx(0.01)  # the smallest of 99 draws
    assert far.pvalue_asymptotic < 1e-6


def test_equality_with_a_categorical_variable():
    g = np.random.default_rng(3)
    a = pd.DataFrame({"u": g.normal(size=60), "c": g.integers(0, 3, 60)})
    b = pd.DataFrame({"u": g.normal(size=50), "c": g.integers(1, 3, 50)})
    r = sp.npdeneq_test(a, b, unordered=["c"], n_boot=99)
    # cell 0 is empty in b: the joint distributions differ
    assert r.pvalue <= 0.05


def test_entropy_statistic_is_the_integral(xy):
    x, y = xy
    r = sp.npdeneq_test(x, y, statistic="entropy", bandwidth=0.5, n_boot=19)

    def f(t, s):
        return np.mean(K((t - s) / 0.5)) / 0.5

    value = quad(lambda t: (f(t, x) ** 0.5 - f(t, y) ** 0.5) ** 2, -9, 9, limit=300)[0]
    assert r.statistic == pytest.approx(0.5 * value, rel=1e-6)


@pytest.mark.parametrize(
    "dist, draw",
    [
        ("normal", lambda g: g.normal(2, 3, 100)),
        ("exponential", lambda g: g.exponential(2.0, 100)),
        ("gamma", lambda g: g.gamma(3.0, 2.0, 100)),
    ],
)
def test_parametric_density_accepts_its_own_family(dist, draw):
    x = draw(np.random.default_rng(5))
    assert sp.npdens_test(x, dist=dist, n_boot=99).pvalue > 0.05


def test_normality_rejects_a_mixture_and_ignores_units():
    g = np.random.default_rng(6)
    x = np.r_[g.normal(-2, 0.6, 60), g.normal(2, 0.6, 60)]
    a = sp.npdens_test(x, n_boot=99)
    b = sp.npdens_test(100 + 25 * x, n_boot=99)
    assert a.pvalue == pytest.approx(0.01)
    assert a.statistic == pytest.approx(b.statistic, rel=1e-8)


def test_independence_statistic_is_the_definition(xy):
    x, y = xy[0][:15], xy[1][:15]
    n, h, g = 15, 0.6, 0.7
    kx = K((x[:, None] - x) / h) / h
    ky = K((y[:, None] - y) / g) / g
    np.fill_diagonal(kx, 0)
    np.fill_diagonal(ky, 0)
    joint = square = cross = 0.0
    for i in range(n):
        for j in range(n):
            joint += kx[i, j] * ky[i, j] / (n * (n - 1))
            for k in range(n):
                cross += kx[i, j] * ky[i, k] / (n * (n - 1) ** 2)
    square = kx.sum() * ky.sum() / (n * (n - 1)) ** 2
    r = sp.npindep_test(x, y, bandwidth=[h, g], n_boot=19)
    assert r.raw == pytest.approx(joint + square - 2 * cross, rel=1e-12)


def test_independence_power_against_uncorrelated_dependence():
    g = np.random.default_rng(8)
    x = g.normal(size=120)
    y = x**2 + 0.3 * g.normal(size=120)
    assert sp.npindep_test(x, y, n_boot=99).pvalue <= 0.02
    assert sp.npindep_test(x, g.normal(size=120), n_boot=99).pvalue > 0.05


def test_symmetry(xy):
    x = xy[0]
    h = 0.5
    e = x - np.median(x)
    k1 = K((e[:, None] - e) / h) / h
    k2 = K((e[:, None] + e) / h) / h
    np.fill_diagonal(k1, 0)
    np.fill_diagonal(k2, 0)
    r = sp.npsym_test(x, bandwidth=h, n_boot=19)
    assert r.raw == pytest.approx((k1 - k2).sum() / (40 * 39), rel=1e-12)
    g = np.random.default_rng(9)
    assert sp.npsym_test(g.exponential(size=120), n_boot=99).pvalue <= 0.02
    # a mirrored sample is exactly symmetric about zero
    both = np.r_[x, -x]
    assert sp.npsym_test(both, center=0.0, n_boot=99).pvalue > 0.3


def test_silverman_counts_modes():
    g = np.random.default_rng(10)
    x = np.r_[g.normal(-3, 0.7, 60), g.normal(3, 0.7, 60)]
    one = sp.silverman_test(x, modes=1, n_boot=99)
    two = sp.silverman_test(x, modes=2, n_boot=99)
    assert one.pvalue <= 0.02 and two.pvalue > 0.05
    grid = np.linspace(-8, 8, 4000)

    def modes(h):
        f = K((grid[:, None] - x) / h).sum(axis=1)
        return int(np.sum((f[1:-1] > f[:-2]) & (f[1:-1] > f[2:])))

    hc = one.statistic
    assert modes(hc * 1.001) == 1 and modes(hc * 0.995) == 2


# -- regression ------------------------------------------------------------
def test_li_wang_statistic_is_the_double_sum(reg):
    r = sp.npspec_test(reg, "lin ~ a + b", bandwidth=[0.6, 0.7], n_boot=19)
    X = np.column_stack([np.ones(90), reg[["a", "b"]]])
    u = reg.lin - X @ np.linalg.lstsq(X, reg.lin, rcond=None)[0]
    u = u.to_numpy()
    k = 1.0
    for v, h in (("a", 0.6), ("b", 0.7)):
        z = reg[v].to_numpy()
        k = k * K((z[:, None] - z) / h) / h
    np.fill_diagonal(k, 0)
    value = (u[:, None] * k * u).sum() / (90 * 89)
    assert r.raw == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize(
    "method", ["li-wang", "ullah", "horowitz-hardle", "hardle-mammen"]
)
def test_functional_form_power_and_null(reg, method):
    bad = sp.npspec_test(reg, "curved ~ a + b", method=method, n_boot=99)
    good = sp.npspec_test(reg, "lin ~ a + b", method=method, n_boot=99)
    assert bad.pvalue <= 0.05 < good.pvalue


def test_functional_form_accepts_a_nonlinear_null(reg):
    ok = sp.npspec_test(reg, "curved ~ a + I(a**2)", x=["a", "b"], n_boot=99)
    assert ok.pvalue > 0.05


def test_lavergne_vuong_is_the_average_over_quadruples():
    g = np.random.default_rng(12)
    n = 10
    d = pd.DataFrame({"w": g.normal(size=n), "x": g.normal(size=n)})
    d["y"] = d.w + g.normal(size=n)
    h, (gw, gx) = 0.8, (0.9, 1.0)
    r = sp.npsig_test(
        d,
        "y",
        ["w", "x"],
        "x",
        method="lavergne-vuong",
        bandwidth=[gw, gx],
        bandwidth_null=h,
        n_boot=19,
    )
    y, w, x = (d[v].to_numpy() for v in ("y", "w", "x"))
    L = K((w[:, None] - w) / h) / h
    M = K((w[:, None] - w) / gw) / gw * K((x[:, None] - x) / gx) / gx
    total = 0.0
    for i, j, k, m in permutations(range(n), 4):
        total += (y[i] - y[k]) * (y[j] - y[m]) * L[i, k] * L[j, m] * M[i, j]
    assert r.raw == pytest.approx(total / (n * (n - 1) * (n - 2) * (n - 3)), rel=1e-9)


def test_significance_separates_the_regressors(reg):
    kw = dict(bandwidth=[0.5, 0.6], n_boot=99)
    a = sp.npsig_test(reg, "irrelevant", ["a", "b"], "a", **kw)
    b = sp.npsig_test(reg, "irrelevant", ["a", "b"], "b", **kw)
    assert a.pvalue <= 0.02 and b.pvalue > 0.05


def test_homoskedasticity(reg):
    assert sp.nphet_test(reg, "het", ["a"], n_boot=99).pvalue <= 0.05
    assert sp.nphet_test(reg, "lin", ["a", "b"], mean="a + b", n_boot=99).pvalue > 0.05


# -- shared behaviour -------------------------------------------------------
def test_missing_values_and_index_do_not_matter(reg):
    holes = reg[["lin", "a", "b"]].copy()
    holes.index = np.arange(90) * 3 + 7
    extra = pd.DataFrame({"lin": [np.nan, 1.0], "a": [0.0, np.nan], "b": [1.0, 2.0]})
    d = pd.concat([extra, holes])
    a = sp.npspec_test(d, "lin ~ a + b", bandwidth=0.6, n_boot=19)
    b = sp.npspec_test(reg, "lin ~ a + b", bandwidth=0.6, n_boot=19)
    assert a.raw == pytest.approx(b.raw, rel=1e-12) and a.n_obs == 90


def test_pvalue_is_reproducible_and_never_zero(xy):
    a = sp.npdeneq_test(*xy, n_boot=39, seed=4)
    b = sp.npdeneq_test(*xy, n_boot=39, seed=4)
    assert a.pvalue == b.pvalue >= 1 / 40
    assert "p" in a.summary() and a.tidy().shape[0] == 1


def test_typed_errors(xy, reg):
    with pytest.raises(MethodIncompatibility, match="statistic"):
        sp.npdeneq_test(*xy, statistic="ks")
    with pytest.raises(MethodIncompatibility, match="dist"):
        sp.npdens_test(xy[0], dist="cauchy")
    with pytest.raises(DataInsufficient):
        sp.npsym_test(np.array([1.0, 2.0]))
    with pytest.raises(MethodIncompatibility):
        sp.npsig_test(reg, "lin", ["a", "b"], "c")
    with pytest.raises((MethodIncompatibility, DataInsufficient)):
        sp.npspec_test(reg.assign(a=1.0), "lin ~ a + b", n_boot=19)
