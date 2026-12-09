"""Batch 6 (tsmisc): sample_quantile type 2, Phillips-Ouliaris Zt
convention, coherence threshold L, tssmooth r(rss) / r(prss), ACD
residual layout.

Reference numbers come from Stata 18 MP and R 4.5.2 runs recorded next to
each test.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.risk.var import averaged_inverted_cdf

# ---------------------------------------------------------------------------
# sp.sample_quantile(type=2): Stata's _pctile integer rule
# ---------------------------------------------------------------------------


def test_type2_integer_product_matches_stata_pctile():
    # Stata 18: set obs 420; gen double x = _n; _pctile x, p(55) -> 231.5
    # (420 * 0.55 == 231.00000000000003 in floating point; R 4.5.2
    # quantile(1:420, .55, type = 2) returns 232).
    x = np.arange(1.0, 421.0)
    assert float(sp.sample_quantile(x, 0.55, type=2)) == pytest.approx(231.5, rel=1e-12)
    # Stata: set obs 100; _pctile x, p(7) -> 7.5 (R type 2 gives 8);
    # _pctile x, p(7.5) -> 8; _pctile x, p(33.3333333333) -> 34
    y = np.arange(1.0, 101.0)
    got = sp.sample_quantile(y, [0.07, 0.075, 0.333333333333], type=2)
    np.testing.assert_allclose(got, [7.5, 8.0, 34.0], rtol=1e-12)


def test_type2_equals_r_away_from_integer_products():
    # Off integer n*p the rule is R's / numpy's averaged_inverted_cdf.
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 60))
        x = rng.standard_normal(n)
        p = rng.uniform(0.0, 1.0, 4)
        np.testing.assert_allclose(
            sp.sample_quantile(x, p, type=2),
            np.quantile(x, p, method="averaged_inverted_cdf"),
            rtol=1e-12,
        )


def test_type2_endpoints_and_rows():
    x = np.array([4.0, 1.0, 3.0, 2.0])
    np.testing.assert_allclose(
        sp.sample_quantile(x, [0.0, 0.5, 1.0], type=2), [1.0, 2.5, 4.0]
    )
    # 2-D: one type-2 quantile per row (row-wise 1, ..., 420 and its double)
    block = np.vstack([np.arange(1.0, 421.0), 2.0 * np.arange(1.0, 421.0)])
    np.testing.assert_allclose(
        averaged_inverted_cdf(block, 0.55), [231.5, 463.0], rtol=1e-12
    )


def test_value_at_risk_historical_type2_uses_stata_rule():
    x = np.arange(1.0, 421.0)
    res = sp.value_at_risk(x, alpha=0.55, type=2)
    # upper tail; 420 * 0.55 = 231.00000000000003 -> mean of the 231st and
    # 232nd order statistics, as Stata's _pctile (231.5)
    assert res.var == pytest.approx(231.5, rel=1e-12)


# ---------------------------------------------------------------------------
# sp.phillips_ouliaris(test="Zt", convention=)
# ---------------------------------------------------------------------------

# PoEdata ``usa`` (Hill, Griffiths and Lim), columns b and f
_USA_B = [
    11.19,
    12.64,
    12.64,
    11.1,
    10.68,
    9.76,
    9.29,
    8.84,
    7.94,
    7.18,
    6.66,
    6.48,
    6.52,
    7.72,
    8.15,
    8.29,
    7.58,
    8.1,
    8.59,
    8.75,
    9.38,
    8.92,
    8.07,
    7.86,
    8.38,
    8.62,
    8.25,
    7.76,
    7.27,
    7.25,
    6.89,
    5.84,
    5.77,
    5.78,
    4.68,
    5.0,
    4.64,
    4.41,
    4.32,
    4.41,
    4.9,
    6.2,
    6.56,
    7.4,
    7.27,
    6.25,
    5.96,
    5.58,
    5.38,
    6.29,
    6.36,
    5.94,
    6.19,
    6.42,
    6.01,
    5.78,
    5.46,
    5.57,
    5.11,
    4.41,
    4.87,
    5.35,
    5.71,
    6.0,
    6.56,
    6.52,
    6.16,
    5.63,
    4.64,
    4.43,
    3.93,
    3.33,
    3.75,
    3.77,
    2.62,
    2.27,
    2.07,
    1.77,
    2.2,
    2.38,
    2.17,
    2.98,
    2.92,
    3.05,
    3.61,
    3.73,
    3.98,
    4.37,
    4.58,
    4.98,
    4.87,
    4.65,
    4.68,
    4.76,
    4.41,
    3.5,
    2.17,
    2.67,
    2.63,
    1.48,
    1.27,
    1.49,
    1.56,
    1.39,
]
_USA_F = [
    9.69,
    10.56,
    11.39,
    9.27,
    8.48,
    7.92,
    7.9,
    8.1,
    7.83,
    6.92,
    6.21,
    6.27,
    6.22,
    6.65,
    6.84,
    6.92,
    6.66,
    7.16,
    7.98,
    8.47,
    9.44,
    9.73,
    9.08,
    8.61,
    8.25,
    8.24,
    8.16,
    7.74,
    6.43,
    5.86,
    5.64,
    4.82,
    4.02,
    3.77,
    3.26,
    3.04,
    3.04,
    3.0,
    3.06,
    2.99,
    3.21,
    3.94,
    4.49,
    5.17,
    5.81,
    6.02,
    5.8,
    5.72,
    5.36,
    5.24,
    5.31,
    5.28,
    5.28,
    5.52,
    5.53,
    5.51,
    5.52,
    5.5,
    5.53,
    4.86,
    4.73,
    4.75,
    5.09,
    5.31,
    5.68,
    6.27,
    6.52,
    6.47,
    5.59,
    4.33,
    3.5,
    2.13,
    1.73,
    1.75,
    1.74,
    1.44,
    1.25,
    1.25,
    1.02,
    1.0,
    1.0,
    1.01,
    1.43,
    1.95,
    2.47,
    2.94,
    3.46,
    3.98,
    4.46,
    4.91,
    5.25,
    5.25,
    5.26,
    5.25,
    5.07,
    4.5,
    3.18,
    2.09,
    1.94,
    0.51,
    0.18,
    0.18,
    0.16,
    0.12,
]

# Stata 18: regress b f [, noconstant | t]; predict double e, resid;
# pperron e, noconstant lags(l) -> r(Zt), r(Zrho)
_STATA_PPERRON = {
    ("n", 1): (-2.8924650108265, -16.691668710575),
    ("n", 4): (-3.0730037689879, -18.845742552761),
    ("c", 1): (-3.409126082971, -20.508094272853),
    ("c", 4): (-3.4346020452649, -20.863445961944),
    ("ct", 1): (-4.3172446738338, -31.947245513927),
    ("ct", 4): (-4.2148362210583, -30.142674209425),
}


@pytest.mark.parametrize("trend,lags", sorted(_STATA_PPERRON))
def test_po_zt_stata_convention_matches_pperron(trend, lags):
    usa = pd.DataFrame({"b": _USA_B, "f": _USA_F})
    zt_ref, zrho_ref = _STATA_PPERRON[(trend, lags)]
    zt = sp.phillips_ouliaris(
        usa, ["b", "f"], trend=trend, test="Zt", lags=lags, convention="stata"
    )
    za = sp.phillips_ouliaris(usa, ["b", "f"], trend=trend, test="Zalpha", lags=lags)
    assert zt.statistic == pytest.approx(zt_ref, rel=1e-10)
    assert za.statistic == pytest.approx(zrho_ref, rel=1e-10)


def test_po_zt_default_is_phillips_ouliaris_divisor_n():
    # Default 'po': s^2 has divisor n in the t statistic, so its first
    # term is the Stata one times sqrt(n / (n - 1)); the second is shared.
    usa = pd.DataFrame({"b": _USA_B, "f": _USA_F})
    po = sp.phillips_ouliaris(usa, ["b", "f"], trend="c", test="Zt", lags=1).statistic
    assert po == pytest.approx(-3.4233607839858817, rel=1e-10)  # unchanged from 1.49
    # Reconstruct both from the residual pieces (identity check)
    y, x = np.asarray(_USA_B), np.asarray(_USA_F)
    X = np.column_stack([np.ones_like(x), x])
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    ul, ut = u[:-1], u[1:]
    n = ul.size
    a = ul @ ut / (ul @ ul)
    e = ut - a * ul
    s2 = e @ e / n
    s2l = s2 + 2 * 0.5 * (e[1:] @ e[:-1]) / n
    second = 0.5 * (s2l - s2) / (np.sqrt(s2l) * np.sqrt(ul @ ul / n**2))
    first_po = (a - 1) * np.sqrt(ul @ ul) / np.sqrt(s2l)
    assert po == pytest.approx(first_po - second, rel=1e-12)
    st = sp.phillips_ouliaris(
        usa, ["b", "f"], trend="c", test="Zt", lags=1, convention="stata"
    ).statistic
    assert st == pytest.approx(first_po * np.sqrt((n - 1) / n) - second, rel=1e-12)


def test_po_convention_refuses_unknown():
    usa = pd.DataFrame({"b": _USA_B, "f": _USA_F})
    with pytest.raises(MethodIncompatibility):
        sp.phillips_ouliaris(usa, ["b", "f"], test="Zt", convention="R")


# ---------------------------------------------------------------------------
# CrossSpectrumResult.coherence_threshold(L=)
# ---------------------------------------------------------------------------


def test_coherence_threshold_L_matches_shumway_stoffer():
    # 453 observations padded to 480 (fast=True), daniell span 19:
    # df = 2 * 19 * 453 / 480 = 35.8625 as astsa::mvspec.
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal(453), rng.standard_normal(453)
    r = sp.cross_spectrum(x, y, spans=19, kernel="daniell", taper=0, fast=True)
    assert r.df == pytest.approx(35.8625, rel=1e-12)
    # R 4.5.2: f <- qf(.999, 2, 35.8625 - 2); f / (18 + f)  (the book's C)
    assert r.coherence_threshold(0.001, L=19) == pytest.approx(
        0.32151748945764769, rel=1e-10
    )
    # f / (35.8625 / 2 - 1 + f): the default L = df / 2
    assert r.coherence_threshold(0.001) == pytest.approx(0.33501347341923826, rel=1e-10)
    # R: f <- qf(.95, 2, 33.8625); f / (18 + f)
    assert r.coherence_threshold(0.05, L=19) == pytest.approx(
        0.15402023721852423, rel=1e-10
    )
    with pytest.raises(MethodIncompatibility):
        r.coherence_threshold(0.001, L=1)


# ---------------------------------------------------------------------------
# TSSmoothResult: rss = r(prss) (double), detail['rss_float'] = r(rss)
# ---------------------------------------------------------------------------

# Stata ``webuse turksales``: sales (float storage)
_TURKSALES = [
    100.0,
    97.84603118896484,
    98.84028625488281,
    100.82749938964844,
    98.90980529785156,
    100.99923706054688,
    101.96526336669922,
    104.12285614013672,
    99.74296569824219,
    102.31163787841797,
    104.23824310302734,
    105.85064697265625,
    102.83794403076172,
    104.60396575927734,
    106.52007293701172,
    106.9322280883789,
    101.75077056884766,
    107.551025390625,
    106.71990203857422,
    108.23949432373047,
    103.03504180908203,
    107.8658676147461,
    107.65140533447266,
    107.368408203125,
    102.74666595458984,
    107.6782455444336,
    111.05171203613281,
    112.02294921875,
    103.70787048339844,
    104.99658966064453,
    110.00567626953125,
    109.83759307861328,
    104.589111328125,
    107.56208038330078,
    109.68416595458984,
    111.45878601074219,
    108.96715545654297,
    108.76558685302734,
    112.96170043945312,
    111.94733428955078,
]


def test_tssmooth_rss_float_reproduces_stata_rss():
    y = pd.Series(_TURKSALES)
    # Stata: tssmooth shwinters double s = sales, parms(.4 .2 .3)
    #   r(rss) = 130.2798346030306; sum of double (sales - s)^2 = 130.27983512328
    shw = sp.tssmooth(y, method="shwinters", alpha=0.4, beta=0.2, gamma=0.3, period=4)
    assert shw.detail["rss_float"] == pytest.approx(130.2798346030306, rel=1e-12)
    assert shw.rss == pytest.approx(130.27983512328, rel=1e-12)
    assert shw.prss is None  # Stata reports no r(prss) for given parms
    # Stata: tssmooth hwinters double s = sales, parms(.4 .2)
    #   r(rss) = 292.1774064601632; double sum 292.17740352149
    hw = sp.tssmooth(y, method="hwinters", alpha=0.4, beta=0.2)
    assert hw.detail["rss_float"] == pytest.approx(292.1774064601632, rel=1e-12)
    assert hw.rss == pytest.approx(292.17740352149, rel=1e-12)


def test_tssmooth_prss_matches_stata_when_estimated():
    # Stata: tssmooth shwinters double s = sales (least squares)
    #   alpha .1310173, beta .1427796, gamma .2998886, r(prss) 106.140928511859
    # Both optimisers stop within ~1e-7 of each other in the parameters;
    # the SSE is flat at the optimum, so the values agree to ~1e-13.
    y = pd.Series(_TURKSALES)
    res = sp.tssmooth(y, method="shwinters", period=4)
    assert res.prss == pytest.approx(106.140928511859, rel=1e-10)
    assert res.prss == res.rss
    assert sp.tssmooth(y, method="exponential").prss is None


# ---------------------------------------------------------------------------
# ACDResult.residuals: presample layout (docs)
# ---------------------------------------------------------------------------


def test_acd_residuals_include_presample():
    rng = np.random.default_rng(0)
    x = rng.exponential(size=500)
    fit = sp.acd(x)
    assert fit.residuals.size == fit.n == 500
    assert fit.n - fit.n_used == 1  # max(r, s) = 1 conditioned on ('tsay')
    np.testing.assert_allclose(fit.psi[0], x.mean(), rtol=1e-12)
    np.testing.assert_allclose(fit.residuals[0], x[0] / x.mean(), rtol=1e-12)
