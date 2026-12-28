"""``sp.tF_critical_value`` against Lee, McCrary, Moreira and Porter (2022).

``_fixtures/lmmp2022_table3.csv`` holds their two tables (Table 3a, 5%, and
Table 3b, 1%; Table 3 Panels A and B in print), copied from the text layer of
the manuscript of 16 February 2022 (https://eml.berkeley.edu/~jmccrary/
LMMP_2_15_22.pdf). R ``ivDiag::tF`` has the 5% critical values only, on another
grid (``test_rd_iv_R_parity.py``). No Stata package: ``ssc describe tf`` and
``search`` find none on 2026-12-29.

The tables are not taken on trust. ``_curve`` computes the critical value
function from its definition in Section 4.2 and Online Appendix B of the
paper: with ``|rho| = 1`` the statistic is ``t^2 = f^2 (f - f0)^2 / f0^2``, the
acceptance region for a small ``f0`` is an interval ``[f_lo, f_hi]`` of
probability ``1 - alpha``, and both ends lie on the curve. Starting from the
asymptote at ``F = q`` (equation (7)), each point ``f_lo = -sqrt(F)`` gives an
``f0``, that gives ``f_hi``, and that a further point of the curve.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

TABLE = pd.read_csv(Path(__file__).parent / "_fixtures" / "lmmp2022_table3.csv")
LEVELS = [0.05, 0.01]


def _table(alpha):
    part = TABLE[TABLE["alpha"] == alpha]
    return part["F"].to_numpy(), part["c"].to_numpy(), part["ratio"].to_numpy()


def _curve(alpha, eps=1e-4, m=400):
    """``(F, sqrt(c), f0)`` along the decreasing part of the function."""
    q = stats.norm.isf(alpha / 2) ** 2

    def asymptote(F):
        return q**3 / (F - q) - (3 * q - q**2 / 2 + q**3 / 6)

    def extend(F, c):
        root = np.sqrt(F)
        f0 = F / (np.sqrt(c) - root)
        high = f0 + stats.norm.isf(alpha - stats.norm.cdf(-root - f0))
        return high**2, (high * (high - f0) / f0) ** 2, f0

    first = q * (1 + eps)
    second = extend(first, asymptote(first))[0]
    F = q + np.geomspace(first - q, second - q, m, endpoint=False)
    c = asymptote(F)
    out = [(F, c, np.zeros(m))]
    while True:
        with np.errstate(invalid="ignore"):
            F, c, f0 = extend(F, c)
        # past sqrt(c) = sqrt(F) a point has no W curve through it
        keep = np.isfinite(c)
        out.append((F[keep], c[keep], f0[keep]))
        if not keep.all():
            break
    F, c, f0 = (np.concatenate(v) for v in zip(*out))
    assert np.all(np.diff(F) > 0)
    return F, np.sqrt(c), f0


@pytest.mark.parametrize("alpha", LEVELS)
def test_the_definition_reproduces_every_entry_of_both_tables(alpha):
    """The paper rounds ``F`` and ``c`` up to three decimals, so an entry lies
    between ``c`` at the printed ``F`` and ``c`` at that ``F`` less 0.001, plus
    0.001."""
    grid, root_c, _ = _curve(alpha)
    F, c, ratio = _table(alpha)
    assert len(F) == 100

    def fn(x):
        return np.interp(x, grid, root_c)

    assert np.all(c >= fn(F) - 1e-6)
    assert np.all(c <= fn(F - 1e-3) + 1e-3 + 1e-6)
    # the third number of each cell, also rounded up
    z = {0.05: 1.96, 0.01: 2.576}[alpha]
    np.testing.assert_allclose(ratio, c / z, rtol=2e-4, atol=1.1e-3)


def test_the_plateau_of_the_one_percent_function():
    """At 1% the curve ends where the hump of the "W" curve touches it (their
    Figure A3: ``f0 = 13.56``, ``F = 252.34``, critical value 2.726)."""
    grid, root_c, f0 = _curve(0.01)
    low = stats.norm.isf(0.005)

    def gap(v):
        f = np.linspace(low * 1.0001, 0.7 * v, 20001)
        return np.max((f * (f - v) / v) ** 2 - np.interp(f**2, grid, root_c) ** 2)

    touch = optimize.brentq(gap, 12, 15)
    tail = f0 > 5
    end = np.interp(touch, f0[tail], grid[tail])
    assert touch == pytest.approx(13.56, abs=5e-3)
    assert end == pytest.approx(252.342, abs=1e-2)
    assert np.interp(end, grid, root_c) == pytest.approx(2.726, abs=1e-3)
    assert sp.tF_critical_value(1e6, alpha=0.01) == 2.726


def test_one_percent_values_are_the_table():
    F, c, _ = _table(0.01)
    for f in (sp.tF_critical_value, sp.tF_adjustment):
        np.testing.assert_allclose([f(x, alpha=0.01) for x in F], c, rtol=1e-14)
    # between two nodes: linear in F, the interpolation the paper recommends
    mid = [sp.tF_critical_value(x, alpha=0.01) for x in (F[1:] + F[:-1]) / 2]
    np.testing.assert_allclose(mid, (c[1:] + c[:-1]) / 2, rtol=1e-12)


@pytest.mark.parametrize("alpha", LEVELS)
def test_never_below_the_exact_function(alpha):
    grid, root_c, _ = _curve(alpha)
    top = {0.05: 104.0, 0.01: 252.0}[alpha]
    F = np.linspace({0.05: 4.0, 0.01: 6.67}[alpha], top, 3000)
    ours = np.array([sp.tF_critical_value(x, alpha=alpha) for x in F])
    # the 5% values come from ivDiag's grid of two decimals, which is not
    # always rounded up
    slack = {0.05: 5e-3, 0.01: 1e-9}[alpha]
    assert np.all(ours >= np.interp(F, grid, root_c) - slack)
    assert np.all(np.diff(ours) <= 1e-12)


@pytest.mark.parametrize("alpha", LEVELS)
def test_size_at_perfect_correlation(alpha):
    """Rejection probability of ``|t| > c(F)`` with ``rho = 1``, integrated over
    ``f ~ N(f0, 1)``: never above the level (their grid of ``f0``)."""
    f = np.linspace(-12, 92, 2_000_001)
    F = f**2
    if alpha == 0.01:
        nodes, c, _ = _table(0.01)
        crit = np.where(F < nodes[0], np.inf, np.interp(F, nodes, c))
    else:
        crit = np.array([sp.tF_critical_value(x) for x in np.linspace(4, 107, 20001)])
        crit = np.where(F < 4, np.inf, np.interp(F, np.linspace(4, 107, 20001), crit))
    for f0 in (0.25, 1, 2.5, 5, 9, 13.5, 14, 16, 25, 80):
        t = np.abs(f * (f - f0) / f0)
        density = stats.norm.pdf(f - f0)
        size = np.sum(density[t > crit]) * (f[1] - f[0])
        assert size <= alpha + 2e-5, (f0, size)


def test_below_the_first_node_and_other_levels():
    assert sp.tF_critical_value(6.669, alpha=0.01) == np.inf
    assert sp.tF_critical_value(np.nan, alpha=0.01) == np.inf
    for alpha in (0.1, 0.02, 0.001):
        with pytest.raises(sp.exceptions.MethodIncompatibility) as caught:
            sp.tF_critical_value(50.0, alpha=alpha)
        assert "Anderson-Rubin" in caught.value.recovery_hint


def test_monotone_non_increasing_in_f():
    grid = [10, 15, 20, 30, 50, 100, 500, 5000]
    vals = [float(sp.tF_critical_value(f)) for f in grid]
    for a, b in zip(vals, vals[1:]):
        assert a >= b - 1e-9


def test_converges_to_z_and_bounded_below():
    assert float(sp.tF_critical_value(1e6)) == pytest.approx(1.96, abs=1e-2)
    for f in (10, 20, 50, 100, 1000):
        assert float(sp.tF_critical_value(f)) >= 1.96 - 1e-9


def test_the_interval_at_99_percent_uses_it():
    rng = np.random.default_rng(5)
    z, u = rng.normal(size=(2, 400))
    d = 0.35 * z + u + rng.normal(size=400)
    df = pd.DataFrame({"y": 0.5 * d + u + rng.normal(size=400), "d": d, "z": z})
    out = sp.iv_diag(df, "y", "d", "z", alpha=0.01, n_boot=0)
    c = sp.tF_critical_value(out.effective_F, alpha=0.01)
    assert 2.726 < c < 90
    np.testing.assert_allclose(out.tF_critical_value, c, rtol=1e-14)
    want = out.beta_2sls + np.array([-1, 1]) * c * out.se_2sls
    np.testing.assert_allclose(out.tF_adjusted_ci, want, rtol=1e-14)
    ar = sp.anderson_rubin_test(df, "y", "d", ["z"], alpha=0.01)
    np.testing.assert_allclose(ar["tF_critical_value"], c, rtol=1e-14)
    assert "naive 2.58" in ar["interpretation"]
    panel = sp.weakrobust(df, "y", "d", ["z"], alpha=0.01, test_vcov="robust")
    np.testing.assert_allclose(panel["tF_critical_value"], c, rtol=1e-14)
    # the report of a fit at this level
    fit = sp.iv("y ~ (d ~ z)", df, robust="hc1", alpha=0.01)
    rep = fit.report() if hasattr(fit, "report") else sp.report(fit)
    assert rep["alternatives"]["tF"]["critical_value"] == pytest.approx(c, rel=1e-9)


@pytest.mark.parametrize("strength", [0.4, 0.6, 1.1, 2.5])
def test_the_99_percent_report_uses_the_table_at_every_strength(strength):
    """The bound of 104.7 belongs to the 5% table: above it the 99% report gave
    the plain interval, narrower than the one just below."""
    rng = np.random.default_rng(3)
    z, u, e = rng.normal(size=(3, 400))
    d = strength * z + u
    df = pd.DataFrame({"y": 0.5 * d + 0.5 * u + e, "d": d, "z": z})
    fit = sp.iv("y ~ (d ~ z)", df, robust="hc1", alpha=0.01)
    rep = fit.report()
    f, b, se = rep["first_stage_F"], fit.params["d"], fit.std_errors["d"]
    c = sp.tF_critical_value(f, alpha=0.01)
    assert 2.726 <= c < np.inf
    assert (rep["status"], rep["ci_method"]) == ("adjusted", "tF")
    assert rep["ci"] == pytest.approx([b - c * se, b + c * se], rel=1e-12)
    assert "no first-stage F" in rep["basis"][0]
    # at 95% the bound applies
    ninety_five = sp.iv("y ~ (d ~ z)", df, robust="hc1").report()
    assert (ninety_five["status"] == "conventional") == (f >= 104.7)
