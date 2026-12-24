"""Extreme value and distribution fits against R.

``_fixtures/_generate_evt_parity.R`` (evir, ismev, extRemes, evd, fExtremes,
lmom) and ``_generate_ghyp_gld_parity.R`` (ghyp, gld, GLDEX, lmom). The R fits
stop at the default tolerance of ``optim``; ``test_tight_references_parity.py``
and ``test_reference_stopping_points.py`` run them to the end, where they agree
with ours to 1e-6.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from statspai.risk import (
    _ghyp,
    _gld,
    decluster,
    fit_distribution,
    gev_fit,
    gpd_fit,
    lmoments,
    pp_fit,
)

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def evt():
    return json.loads((FIX / "evt_parity.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def laws():
    return json.loads((FIX / "ghyp_gld_parity.json").read_text(encoding="utf-8"))


def test_gpd_pwm_is_evir(evt):
    fit = gpd_fit(evt["x"], 1.5, method="pwm")
    np.testing.assert_allclose([fit.xi, fit.beta], evt["gpd_pwm"]["est"], rtol=1e-10)
    ref = np.reshape(evt["gpd_pwm"]["vcov"], (2, 2))
    np.testing.assert_allclose(np.abs(fit.vcov), np.abs(ref), rtol=1e-10)
    # evir reports the covariance of beta with -xi: its off-diagonal sign is
    # that of Hosking and Wallis's k. test_risk_evt_tools confirms ours by
    # simulation
    assert fit.vcov.loc["xi", "beta"] < 0 < ref[0, 1]


def test_gpd_extrapolation_is_evir_riskmeasures(evt):
    fit = gpd_fit(evt["x"], 1.5)
    ref = np.array(evt["gpd_risk"], dtype=float)
    with pytest.warns(UserWarning, match="extrapolated"):
        got = fit.risk_measures(ref[:, 0], extrapolate=True)
    # evir's optimum is good to about 5e-5 in xi; quantile at p = 0.5 is near 0
    np.testing.assert_allclose(got["quantile"], ref[:, 1], atol=2e-4)
    np.testing.assert_allclose(got["sfall"], ref[:, 2], atol=1e-3)


def test_gev_pwm_is_lmom_pelgev(evt):
    mx = np.reshape(evt["x"], (-1, 20)).max(axis=1)
    np.testing.assert_allclose(
        lmoments(mx, 5).table["l_moment"][:2], evt["samlmu"][:2], rtol=1e-12
    )
    np.testing.assert_allclose(
        lmoments(mx, 5).table["ratio"][2:], evt["samlmu"][2:], rtol=1e-10
    )
    fit = gev_fit(evt["x"], 20, method="pwm")
    loc, scale, k = evt["gev_pwm"]
    # pelgev solves for the shape with a rational approximation (5e-7)
    np.testing.assert_allclose([fit.mu, fit.sigma], [loc, scale], rtol=2e-6)
    assert fit.xi == pytest.approx(-k, abs=2e-6)


@pytest.mark.parametrize("r", [1, 2, 4])
def test_r_largest_is_ismev_rlarg(evt, r):
    fit = gev_fit(evt["x"], 20, r=r)
    ref = evt["rlarg"][f"r{r}"]
    assert -fit.loglik == pytest.approx(ref["nllh"], abs=1e-7)
    np.testing.assert_allclose([fit.mu, fit.sigma, fit.xi], ref["est"], atol=3e-5)
    np.testing.assert_allclose(fit.se[["mu", "sigma", "xi"]], ref["se"], rtol=5e-5)


def test_r_largest_with_missing_order_statistics(evt):
    top = -np.sort(-np.reshape(evt["x"], (-1, 20)), axis=1)[:, :4]
    top[3, 2:] = np.nan
    fit = gev_fit(top, r=4)
    ref = evt["rlarg_missing"]
    assert -fit.loglik == pytest.approx(ref["nllh"], abs=1e-7)
    np.testing.assert_allclose([fit.mu, fit.sigma, fit.xi], ref["est"], atol=3e-5)


def test_point_process_is_extremes_fevd(evt):
    fit = pp_fit(evt["x"], 1.5, npy=250)
    ref = evt["pp"]
    assert -fit.loglik == pytest.approx(ref["nllh"], abs=1e-7)
    np.testing.assert_allclose([fit.mu, fit.sigma, fit.xi], ref["est"], atol=3e-5)
    np.testing.assert_allclose(fit.se, ref["se"], rtol=5e-4)


def test_gpd_return_level_is_evd_fpot(evt):
    fit = gpd_fit(evt["x"], 1.5)
    got = fit.return_level(20 * 250)
    level, shape = evt["fpot"]["est"]
    assert got["level"] == pytest.approx(level, rel=2e-5)
    assert fit.xi == pytest.approx(shape, abs=2e-5)
    # evd interpolates the profile on a mesh; test_risk_evt_tools checks our
    # end points against the likelihood itself
    np.testing.assert_allclose(got[["lower", "upper"]], evt["fpot"]["ci"], rtol=5e-5)


def test_gev_return_level_is_evd_fgev(evt):
    fit = gev_fit(evt["x"], 20)
    got = fit.return_level(20)
    assert got["level"] == pytest.approx(evt["fgev"]["est"][0], rel=2e-5)
    np.testing.assert_allclose(got[["lower", "upper"]], evt["fgev"]["ci"], rtol=1e-4)
    wald = fit.return_level(20, interval="wald")
    se = (wald["upper"] - wald["lower"]) / 2 / 1.959963984540054
    assert se == pytest.approx(evt["fgev"]["se"][0], rel=2e-5)


@pytest.mark.parametrize("r", [1, 3])
def test_decluster_is_evd_clusters(evt, r):
    got = decluster(evt["x"], 1.5, run_length=r)
    np.testing.assert_allclose(got.maxima, evt[f"clusters{r}"], rtol=0, atol=0)


def test_automatic_decluster_is_extremes(evt):
    got = decluster(evt["x"], 1.5, method="intervals")
    assert got.n_clusters == evt["auto"]


# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ghyp", "hyp", "nig", "vg"])
def test_hyperbolic_fits_are_ghyp(laws, name):
    ref = laws[name]
    fit = fit_distribution(laws["x"], name)
    sym = fit_distribution(laws["x"], name, fixed={"beta": 0})
    assert fit.loglik == pytest.approx(ref["loglik"], abs=1e-6)
    assert fit.aic == pytest.approx(ref["aic"], abs=2e-6)
    assert sym.loglik == pytest.approx(ref["loglik_sym"], abs=1e-6)
    assert fit.lr_test(sym)["pvalue"] == pytest.approx(ref["lr_p"], rel=1e-5)
    lam, alpha, delta, beta, mu = ref["est"]
    want = {"mu": mu, "alpha": alpha, "delta": delta, "beta": beta, "lambda": lam}
    # ghyp's search stops there; Newton steps on the same likelihood from its
    # estimates give ours to 1e-9 (test_reference_stopping_points.py)
    for key, value in fit.params.items():
        assert value == pytest.approx(want[key], rel=2e-6)
    mean, var = _ghyp.moments(name, np.asarray(fit.params))
    np.testing.assert_allclose([mean, var], ref["moments"], rtol=2e-6)


@pytest.mark.parametrize(
    "name, theta",
    [
        ("ghyp", [0.1, 0.9, 1.4, 0.2, 0.6]),
        ("nig", [0.1, 0.8, 1.2, -0.3]),
        ("vg", [0.1, 1.6, 0.25, 1.7]),
    ],
)
def test_hyperbolic_law_is_ghyp(laws, name, theta):
    ref, q, theta = laws["at"][name], np.array(laws["q"]), np.array(theta)
    np.testing.assert_allclose(_ghyp.pdf(name, q, theta), ref["pdf"], rtol=1e-12)
    # ghyp integrates numerically, to about 1e-8
    np.testing.assert_allclose(_ghyp.cdf(name, q, theta), ref["cdf"], rtol=1e-6)
    assert _ghyp.tail_mean(name, 0.05, theta) == pytest.approx(ref["es"], rel=1e-6)


@pytest.mark.parametrize("name, key", [("gld", "gld_fkml"), ("gld_rs", "gld_rs")])
def test_lambda_law_is_gld(laws, name, key):
    ref = laws[key]
    theta = np.array(ref["lambda"])
    np.testing.assert_allclose(_gld.ppf(name, ref["u"], theta), ref["q"], rtol=1e-12)
    np.testing.assert_allclose(_gld.pdf(name, ref["q"], theta), ref["d"], rtol=1e-8)


@pytest.mark.parametrize(
    "name, key", [("gld", "gldex_lm_fmkl"), ("gld_rs", "gldex_lm_rs")]
)
def test_lambda_lmoment_fit_is_gldex(laws, name, key):
    fit = fit_distribution(laws["x"], name, method="lmom")
    # GLDEX minimises the squared distance of the ratios with a loose
    # tolerance; ours solves the equations (test_reference_stopping_points.py)
    np.testing.assert_allclose(fit.params, laws[key], atol=5e-7)


def test_lambda_ml_fit_beats_gld(laws):
    fit = fit_distribution(laws["x"], "gld")
    x = np.array(laws["x"])
    at_ref = float(np.sum(_gld.logpdf("gld", x, np.array(laws["gld_ml"]))))
    assert at_ref == pytest.approx(laws["gld_ml_loglik"], abs=1e-7)
    assert 0 <= fit.loglik - at_ref < 1e-4  # gld stops its Nelder-Mead search early
    # and Newton steps from its values give ours (test_reference_stopping_points.py)
    np.testing.assert_allclose(fit.params, laws["gld_ml"], rtol=2e-6)
