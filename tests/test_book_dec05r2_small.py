"""Five small items from the 2026-12-05 textbook reports (round 2).

* sp.jarque_bera (dogan 16) against R tseries::jarque.bera.test;
* sp.histogram (hansen-prob B5) against R hist(), Stata
  twoway__histogram_gen and numpy.histogram;
* sp.qreg(vce='statsmodels') (paccagnini C5) against statsmodels QuantReg;
* sp.lpoly(bandwidth='rot') (clarke A4) against Stata 18 lpoly r(bwidth);
* sp.garch(ssc='stata') (dogan 2) against Stata 18 arch, vce(robust).

The data are generated here and rounded to six decimals; the reference
runs read the same numbers from a CSV written from these arrays.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

# ---------------------------------------------------------------- 1. JB


def _jb_data() -> np.ndarray:
    rng = np.random.default_rng(16)
    return np.round(rng.standard_t(7, 250) + 0.15 * rng.gamma(2, 1, 250), 6)


def test_jarque_bera_matches_tseries():
    # R 4.x: r <- tseries::jarque.bera.test(x); r$statistic; r$p.value
    #        moments::skewness(x); moments::kurtosis(x)
    # statsmodels.stats.stattools.jarque_bera(x) gives the same four numbers.
    res = sp.jarque_bera(pd.Series(_jb_data(), name="r"))
    assert res.statistic == pytest.approx(14.193876973137776, rel=1e-12)
    assert res.pvalue == pytest.approx(0.00082763486381798312, rel=1e-11)
    assert res.skewness == pytest.approx(0.040029100387637136, rel=1e-12)
    assert res.kurtosis == pytest.approx(4.1645612366508908, rel=1e-12)
    assert (res.df, res.n, res.n_dropped, res.variable) == (2, 250, 0, "r")


def test_jarque_bera_missing_values_and_degenerate_input():
    x = _jb_data()
    df = pd.DataFrame({"x": np.concatenate([x, [np.nan, np.nan]])})
    dropped = sp.jarque_bera(df, "x")
    assert (dropped.n, dropped.n_dropped) == (250, 2)
    assert dropped.statistic == pytest.approx(sp.jarque_bera(x).statistic, rel=1e-14)
    with pytest.raises(DataInsufficient):
        sp.jarque_bera(df, "x", missing="raise")
    with pytest.raises(DataInsufficient):
        sp.jarque_bera(np.full(10, 2.5))  # no variation
    with pytest.raises(DataInsufficient):
        sp.jarque_bera([1.0, 2.0])
    with pytest.raises(MethodIncompatibility):
        sp.jarque_bera(df)  # a frame needs column=


# ----------------------------------------------------------- 2. histogram


def _gamma_537() -> np.ndarray:
    rng = np.random.default_rng(2)
    rng.normal(10, 3, 60)  # the draws of the companion 60-row sample
    return np.round(rng.gamma(3, 2, 537), 6)


def test_histogram_matches_r_and_stata():
    x = _gamma_537()
    # R: h <- hist(x, plot = FALSE); h$breaks; h$counts
    r = sp.histogram(x)
    assert r.edges.tolist() == [float(v) for v in range(0, 25, 2)]
    assert r.counts.tolist() == [54, 143, 117, 100, 54, 40, 17, 4, 3, 3, 1, 1]
    assert r.density[1] == pytest.approx(0.13314711359404097, rel=1e-15)
    assert float(np.sum(r.density * r.width)) == pytest.approx(1.0, abs=1e-14)
    # Stata 18: set type double; twoway__histogram_gen x, gen(h mid) density
    # (23 bins of width r(width) = .99185052173913 from r(start) = .491872)
    s = sp.histogram(x, bins="stata")
    assert len(s.counts) == 23
    assert s.width[0] == pytest.approx(0.99185052173913, rel=1e-13)
    stata_h = [
        0.0544474426449811,
        0.0882424070453141,
        0.152077339801499,
        0.110772383312203,
        0.107017387267721,
        0.146444845734777,
    ]
    np.testing.assert_allclose(s.density[:6], stata_h, rtol=1e-13)
    assert s.mid[0] == pytest.approx(0.987797260869565, rel=1e-13)
    # numpy.histogram(x, 13, density=True)
    dens, edges = np.histogram(x, 13, density=True)
    k = sp.histogram(x, bins=13)
    np.testing.assert_allclose(k.edges, edges, rtol=0, atol=0)
    np.testing.assert_allclose(k.density, dens, rtol=1e-14)


def test_histogram_edge_values_closure_and_degenerate_input():
    # every value is an integer and the breaks fall on even integers
    x = np.array(
        [0, 1, 2, 2, 2, 3, 4, 4, 5, 6, 6, 6, 6, 7, 8, 8, 8, 9, 10, 10]
        + [1, 3, 5, 7, 9, 2, 4, 6, 8, 10],
        dtype=float,
    )
    # R hist(x)$counts: right-closed (0,2], ..., with 0 in the first cell
    assert sp.histogram(x).counts.tolist() == [7, 5, 7, 6, 5]
    # Stata twoway__histogram_gen, density: h * N * width = 3 6 5 7 9
    stata = sp.histogram(x, bins="stata")
    assert stata.edges.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    assert stata.counts.tolist() == [3, 6, 5, 7, 9]
    # R: hist(rep(5, 7))$breaks is 0 5 with all seven in the cell
    const = sp.histogram(np.full(7, 5.0))
    assert (const.edges.tolist(), const.counts.tolist()) == ([0.0, 5.0], [7])
    with pytest.raises(MethodIncompatibility):
        sp.histogram(np.full(7, 5.0), bins="stata")
    with pytest.raises(MethodIncompatibility):
        sp.histogram(x, bins=[0.0, 5.0, 9.0])  # 10 is outside the edges
    with_nan = sp.histogram(np.append(x, np.nan))
    assert (with_nan.n, with_nan.n_dropped) == (30, 1)


# ------------------------------------------------- 3. qreg, statsmodels SE


def _qreg_data() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    x1 = np.round(rng.normal(size=n), 6)
    x2 = np.round(rng.uniform(0, 3, n), 6)
    y = np.round(1 + 0.5 * x1 - 0.8 * x2 + rng.standard_t(4, n) * (1 + 0.3 * x2), 6)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# statsmodels 0.15.0: QuantReg(y, add_constant(X)).fit(q, p_tol=1e-12,
# max_iter=5000) (default vcov='robust', kernel='epa', bandwidth='hsheather')
_SM = {
    0.2: (
        [0.2737797738306078, 0.3520202389516136, -1.1853632207304265],
        [0.22739331806020222, 0.11053429690885501, 0.1334029423518419],
    ),
    0.5: (
        [1.0661466757197418, 0.5494014817828087, -0.8527986143431826],
        [0.1932204742488025, 0.10117090466929628, 0.11406375081185047],
    ),
    0.75: (
        [1.9825200793948792, 0.6538421264051987, -0.7262746584728981],
        [0.2365860129591439, 0.12452653465336376, 0.13988607469079764],
    ),
}


@pytest.mark.parametrize("tau", [0.2, 0.5, 0.75])
def test_qreg_statsmodels_covariance_at_statsmodels_coefficients(tau):
    # the covariance formula, evaluated at statsmodels' own coefficients
    from statspai.regression.quantile import _statsmodels_vcov

    df = _qreg_data()
    Y = df["y"].to_numpy()
    X = np.column_stack([np.ones(len(df)), df["x1"], df["x2"]])
    beta, bse = _SM[tau]
    V, _ = _statsmodels_vcov(Y, X, Y - X @ np.array(beta), tau)
    np.testing.assert_allclose(np.sqrt(np.diag(V)), bse, rtol=1e-12)


@pytest.mark.parametrize("tau", [0.2, 0.5])
def test_qreg_statsmodels_end_to_end(tau):
    # statsmodels' IRLS stops within ~1e-6 of the exact LP coefficients;
    # where it leaves the interpolated residuals non-positive (these two
    # quantiles) the SEs agree to the precision of its coefficients.
    res = sp.qreg(_qreg_data(), y="y", x=["x1", "x2"], quantile=tau, vce="statsmodels")
    beta, bse = _SM[tau]
    np.testing.assert_allclose(res.params.to_numpy(), beta, rtol=1e-5)
    np.testing.assert_allclose(res.std_errors.to_numpy(), bse, rtol=3e-7)
    assert res.model_info["vce"] == "statsmodels"


def test_qreg_statsmodels_refusals():
    df = _qreg_data()
    with pytest.raises(MethodIncompatibility):
        sp.qreg(df, y="y", x=["x1"], vce="statsmodels", weights=np.ones(len(df)))
    # n = 20, tau = 0.02: the Hall-Sheather h puts tau - h below zero
    with pytest.raises(MethodIncompatibility):
        sp.qreg(df.head(20), y="y", x=["x1"], quantile=0.02, vce="statsmodels")


# ------------------------------------------------------ 4. lpoly ROT


def _lpoly_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 150
    x = rng.gamma(2, 2, n)
    y = np.exp(-x / 3) * np.cos(x) + 0.05 * x**2 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"y": np.round(y, 6), "x": np.round(x, 6)})


@pytest.mark.parametrize(
    "kernel, degree, stata_bwidth",
    [
        # Stata 18: lpoly y x, degree(d) kernel(k) nograph; di r(bwidth)
        ("epanechnikov", 1, 0.640582808600979),  # kernel(epan2)
        ("gaussian", 1, 0.289269750998361),
        ("epan", 0, 0.286445100942562),  # Stata's default lpoly y x
        ("uniform", 3, 1.63724750138442),  # kernel(rectangle)
        ("biweight", 3, 2.08755885066863),
    ],
)
def test_lpoly_rot_bandwidth_matches_stata(kernel, degree, stata_bwidth):
    res = sp.lpoly(
        _lpoly_data(),
        y="y",
        x="x",
        degree=degree,
        kernel=kernel,
        bandwidth="rot",
        n_grid=3,
        ci=False,
    )
    # 1e-12 for degree 1; the degree p + 3 = 6 polynomial of degree 3
    # carries Stata's rounding at ~1e-10
    assert res.bandwidth == pytest.approx(
        stata_bwidth, rel=1e-12 if degree < 2 else 1e-9
    )


def test_lpoly_rot_fit_and_pilot_match_stata():
    # Stata 18: lpoly y x, degree(1) kernel(epan2) gen(g s) se(e) n(5)
    #   r(bwidth) .640582808600979, r(pwidth) .960874212901469 (1.5 x ROT)
    res = sp.lpoly(
        _lpoly_data(),
        y="y",
        x="x",
        degree=1,
        kernel="epanechnikov",
        bandwidth="rot",
        grid=np.array([0.268468, 3.4857425, 6.703017]),
        se_method="stata",
    )
    assert res.pwidth == pytest.approx(0.960874212901469, rel=1e-12)
    np.testing.assert_allclose(
        res.fitted, [0.696298034998732, 0.245977329020728, 2.21824876000351], rtol=1e-11
    )
    np.testing.assert_allclose(
        res.se, [0.139631890804865, 0.0472191227113233, 0.122055754498758], rtol=1e-10
    )


def test_lpoly_rot_refuses_a_polynomial_outcome():
    # y exactly linear in x: m'' = 0 and the rule-of-thumb is infinite
    x = np.linspace(0, 1, 50)
    df = pd.DataFrame({"x": x, "y": 2.0 + 3.0 * x})
    with pytest.raises(MethodIncompatibility):
        sp.lpoly(df, y="y", x="x", degree=1, bandwidth="rot")
    with pytest.raises(MethodIncompatibility):
        sp.lpoly(df.head(5), y="y", x="x", degree=1, bandwidth="rot")
    with pytest.raises(MethodIncompatibility):
        sp.lpoly(df, y="y", x="x", bandwidth="silverman")


# ----------------------------------------------------- 5. garch, Stata ssc


def _garch_series() -> np.ndarray:
    rng = np.random.default_rng(20261205)
    # draws of the two companion samples generated from the same stream
    rng.uniform(0, 10, 300)
    rng.normal(0, 0.4, 300)
    rng.normal(size=400)
    rng.uniform(0, 3, 400)
    rng.standard_t(4, 400)
    T = 1500
    om, a, b = 0.05, 0.08, 0.9
    e = np.zeros(T)
    h = np.zeros(T)
    h[0] = om / (1 - a - b)
    z = rng.standard_t(6, T) / np.sqrt(1.5)
    for t in range(T):
        if t > 0:
            h[t] = om + a * e[t - 1] ** 2 + b * h[t - 1]
        e[t] = np.sqrt(h[t]) * z[t]
    return np.round(0.03 + e, 6)


@pytest.fixture(scope="module")
def garch_fits():
    y = _garch_series()
    return (
        sp.garch(y, vce="robust"),
        sp.garch(y, vce="robust", ssc="stata"),
    )


def test_garch_robust_stata_small_sample_factor(garch_fits):
    plain, stata = garch_fits
    # Stata 18 at our estimates:
    #   arch r, arch(1) garch(1) vce(robust) from(b0, copy) iterate(0)
    # with b0 = our (mu, alpha, beta, omega). There e(V) is exactly
    # N/(N-1) V_oim V_opg^-1 V_oim (max deviation 5e-13), and:
    se = stata.std_errors
    assert se["mu"] == pytest.approx(0.0344564370029981, rel=1e-6)
    # the variance coefficients carry Stata's numerical Hessian (its OIM
    # SEs differ from our analytic ones by up to 3e-5)
    assert se["omega"] == pytest.approx(0.030820560075561, rel=2e-4)
    assert se["alpha[1]"] == pytest.approx(0.0181746158510817, rel=2e-4)
    assert se["beta[1]"] == pytest.approx(0.0302934153772463, rel=2e-4)
    n = plain.n
    np.testing.assert_allclose(
        stata.vcov.to_numpy(), plain.vcov.to_numpy() * n / (n - 1), rtol=1e-13
    )
    assert (stata.ssc, plain.ssc) == ("stata", None)


def test_garch_ssc_leaves_oim_alone_and_refuses_unknown():
    y = _garch_series()[:400]
    oim = sp.garch(y, vce="oim")
    oim_stata = sp.garch(y, vce="oim", ssc="stata")
    np.testing.assert_allclose(oim_stata.se_vec, oim.se_vec, rtol=1e-14)
    with pytest.raises(MethodIncompatibility):
        sp.garch(y, vce="robust", ssc="hc1")
