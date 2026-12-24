"""``sp.ivqreg``: the search, its analytic standard errors, several
instruments and several endogenous regressors.

* ``_fixtures/parts_m1_ivqreg_Stata.csv`` (``_generate_parts_m1_ivqreg.do``):
  Stata ``ivqregress iqr`` with its robust standard errors.
* ``_fixtures/parts_m1_ivqreg_R.json`` (``_generate_parts_m1_ivqreg.R``): the
  inverse quantile regression programmed on ``quantreg::rq``.

Stata reports the best point of a grid, so its coefficients are as precise as
the spacing of that grid. The cause is shown, not assumed: at Stata's point
the instrument coefficient is still off zero and ours is zero, and our
covariance evaluated at Stata's coefficients equals Stata's.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.regression._ivqr_core import analytic_vcov, residual_bandwidth
from statspai.regression.quantile import _qreg_fit

FIX = Path(__file__).parent / "_fixtures"
NAMES = ["d1", "x", "_cons"]
KERNELS = {  # Stata's name: ours
    "epanechnikov": "epan",
    "epan2": "epanechnikov",
    "biweight": "biweight",
    "gaussian": "gaussian",
    "parzen": "parzen",
    "rectangle": "uniform",
    "triangle": "triangular",
}
BWIDTHS = {
    "silverman": "silverman",
    "hsheather": "hsheather",
    "bofinger": "bofinger",
    "07": 0.7,
}


@pytest.fixture(scope="module")
def stata():
    t = pd.read_csv(FIX / "parts_m1_ivqreg_Stata.csv", na_values=".")
    return dict(zip(t["key"].str.strip(), t["value"]))


@pytest.fixture(scope="module")
def R():
    return json.loads((FIX / "parts_m1_ivqreg_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def small():
    return pd.read_csv(FIX / "parts_m1_ivqreg_small.csv")


@pytest.fixture(scope="module")
def multi():
    return pd.read_csv(FIX / "parts_m1_ivqreg_multi.csv")


def _arrays(d, instruments):
    Y, D = d["y"].to_numpy(), d[["d1"]].to_numpy()
    X = np.column_stack([d["x"], np.ones(len(d))])
    W = np.column_stack([X, d[instruments]])
    return Y, D, X, W @ np.linalg.lstsq(W, D, rcond=None)[0]


def _at_stata(stata, key, d, instruments, tau, **kwargs):
    """(our covariance, Stata's covariance, bandwidth, |b| at Stata's point)."""
    Y, D, X, D_hat = _arrays(d, instruments)
    b = np.array([stata[f"{key}.b.{v}"] for v in NAMES])
    V, h = analytic_vcov(Y, D, X, D_hat, b[:1], b[1:], tau, **kwargs)
    ref = np.array([[stata[f"{key}.V.{r}.{c}"] for c in NAMES] for r in NAMES])
    left = _qreg_fit(Y - D[:, 0] * b[0], np.column_stack([X, D_hat]), tau)[2]
    return V, ref, h, abs(float(left))


@pytest.mark.parametrize("q", [25, 50, 75])
def test_small_sample_solves_the_equation_and_matches_stata(stata, small, q):
    key, tau = f"small.q{q}", q / 100
    fit = sp.ivqreg(small, "y", "d1", "z1", ["x"], tau=tau)
    b = np.array([stata[f"{key}.b.{v}"] for v in NAMES])
    ours = fit.params[["d1", "x", "Intercept"]].to_numpy()
    assert abs(float(fit.diagnostics["b_hat_at_alpha"][0])) < 1e-12
    np.testing.assert_allclose(ours, b, atol=2e-3)
    V, ref, h, left = _at_stata(stata, key, small, ["z1"], tau)
    assert left > 1e-9  # Stata stopped at a grid point, not at the root
    np.testing.assert_allclose(V, ref, rtol=1e-9)
    assert h == pytest.approx(stata[f"{key}.bwidth"], rel=1e-9)


def test_default_search_no_longer_stops_off_the_root(stata, small):
    """The descent from the best of 41 points ended at 0.8129, where the
    instrument coefficient is 0.039; Stata's estimate is 1.149."""
    fits = [sp.ivqreg(small, "y", "d1", "z1", ["x"], n_grid=m) for m in (11, 41, 401)]
    for fit in fits:
        assert fit.params["d1"] == pytest.approx(stata["small.q50.b.d1"], abs=2e-3)
        assert abs(float(fit.diagnostics["b_hat_at_alpha"][0])) < 1e-12


@pytest.mark.parametrize("name", list(KERNELS))
def test_kernels_of_the_analytic_covariance(stata, multi, name):
    V, ref, _, _ = _at_stata(
        stata, f"kernel.{name}", multi, ["z1", "z2", "z3"], 0.3, kernel=KERNELS[name]
    )
    np.testing.assert_allclose(V, ref, rtol=1e-9)


@pytest.mark.parametrize("name", list(BWIDTHS))
def test_bandwidths_of_the_analytic_covariance(stata, multi, name):
    V, ref, h, _ = _at_stata(
        stata, f"bwidth.{name}", multi, ["z1", "z2", "z3"], 0.3, bwidth=BWIDTHS[name]
    )
    assert h == pytest.approx(stata[f"bwidth.{name}.bwidth"], rel=1e-9)
    np.testing.assert_allclose(V, ref, rtol=1e-9)


def test_project_is_statas_treatment_of_several_instruments(stata, multi):
    zs = ["z1", "z2", "z3"]
    fit = sp.ivqreg(multi, "y", "d1", zs, ["x"], tau=0.5, project=True)
    b = np.array([stata[f"over.q50.b.{v}"] for v in NAMES])
    ours = fit.params[["d1", "x", "Intercept"]].to_numpy()
    np.testing.assert_allclose(ours, b, atol=5e-4)
    V, ref, _, left = _at_stata(stata, "over.q50", multi, zs, 0.5)
    assert abs(float(fit.diagnostics["b_hat_at_alpha"][0])) < 1e-12 < left
    np.testing.assert_allclose(V, ref, rtol=1e-9)
    order = ["d1", "x", "Intercept"]
    np.testing.assert_allclose(fit.vcov().loc[order, order], ref, rtol=2e-2)
    identity = sp.ivqreg(multi, "y", "d1", zs, ["x"], tau=0.5)
    assert abs(identity.params["d1"] - fit.params["d1"]) > 1e-3


@pytest.mark.parametrize("tau", [0.25, 0.5, 0.75])
def test_two_endogenous_regressors_match_quantreg(R, multi, tau):
    ref = R["two_endog"][str(tau)]
    fit = sp.ivqreg(multi, "y", ["d1", "d2"], ["z1", "z2"], ["x"], tau=tau)
    want = [ref["const"], ref["d1"], ref["d2"], ref["x"]]
    assert max(map(abs, ref["z"])) < 1e-12
    np.testing.assert_allclose(fit.params, want, rtol=1e-10)
    assert np.isfinite(fit.std_errors).all()


@pytest.mark.parametrize("tau", [0.25, 0.5, 0.75])
def test_identity_weight_matches_the_minimum_found_in_r(R, multi, tau):
    ref = R["over_identified"][str(tau)]
    fit = sp.ivqreg(multi, "y", "d1", ["z1", "z2", "z3"], ["x"], tau=tau)
    sd = multi[["z1", "z2", "z3"]].std(ddof=0).to_numpy()
    crit = float(np.sum((fit.diagnostics["b_hat_at_alpha"] * sd) ** 2))
    # both minima sit at a kink; R's optimize() resolves it to 1e-8 of alpha
    assert crit <= ref["criterion"] * (1 + 1e-12)
    assert crit == pytest.approx(ref["criterion"], rel=1e-7)
    assert fit.params["d1"] == pytest.approx(ref["d1"], rel=1e-6)


def test_analytic_standard_errors_agree_with_the_bootstrap(multi):
    fit = sp.ivqreg(multi, "y", "d1", "z1", ["x"])
    boot = sp.ivqreg(multi, "y", "d1", "z1", ["x"], bootstrap=60)
    ratio = boot.std_errors / fit.std_errors
    assert ratio.between(0.6, 1.6).all()  # 60 draws: 9% Monte Carlo error


def test_units_of_the_analytic_covariance(multi):
    base = sp.ivqreg(multi, "y", "d1", "z1", ["x"], bwidth=0.5)
    d = multi.assign(y=multi.y * 1e6, x=multi.x * 1e-4)
    got = sp.ivqreg(d, "y", "d1", "z1", ["x"], bwidth=0.5e6)
    unit = np.array([1e6, 1e6, 1e10])
    np.testing.assert_allclose(got.std_errors / unit, base.std_errors, rtol=1e-6)
    np.testing.assert_allclose(got.params / unit, base.params, rtol=1e-9)


def test_refused_inputs(multi):
    with pytest.raises(ValueError, match="kernel must be"):
        sp.ivqreg(multi, "y", "d1", "z1", kernel="box")
    with pytest.raises(ValueError, match="bwidth must be"):
        sp.ivqreg(multi, "y", "d1", "z1", bwidth="scott")
    with pytest.raises(ValueError, match="positive"):
        residual_bandwidth(np.arange(9.0), 0.5, -1.0)
    with pytest.raises(sp.MethodIncompatibility, match="outside"):
        sp.ivqreg(multi.head(60), "y", "d1", "z1", tau=0.02, bwidth="bofinger")
