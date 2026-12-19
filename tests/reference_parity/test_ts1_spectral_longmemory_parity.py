"""Cross-spectrum, Yule-Walker, GPH and ARFIMA against R and Stata.

Frozen references on committed files (no R or Stata at test time):

* ``sp.cross_spectrum`` against R ``stats::spec.pgram`` on ``ts1_xy.csv``;
* ``sp.ar_yw`` against R ``stats::ar(method = "yule-walker")`` and its
  ``predict`` on ``ts1_ar2.csv``;
* ``sp.gph`` against R ``fracdiff::fdGPH`` and Stata ``gphudak`` (SSC) on
  ``ts1_fd.csv``;
* ``sp.arfima`` against Stata 18 ``arfima`` (exact maximum likelihood) and
  R ``longmemo::WhittleEst`` (Whittle) on ``ts1_fd.csv``.

``_fixtures/_generate_ts1_data.py`` writes the series (four decimals, so
every reader parses the same doubles), ``_generate_ts1_R.R`` and
``_generate_ts1_Stata.do`` the references with their versions.

Tolerances
----------
* 1e-10 relative for the spectra, the Yule-Walker fit and the GPH
  regression: finite sums and one least-squares fit on the same numbers
  (observed below 1e-12; the phase is compared modulo 2 pi).
* ARFIMA exact ML: both programs maximise the same Gaussian likelihood
  with their own optimiser and take numerical second derivatives. Stata
  was run with ``tolerance(1e-10)``. Log-likelihood 1e-8 relative (Stata's
  value sits up to 7e-9 from the exact Gaussian density as d nears 1/2,
  see ``test_arfima_parity.py``), estimates 2e-6 absolute (observed
  1.6e-7), standard errors 5e-5 relative (observed 9e-6). Two cases are
  wider and say why next to the number.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "ts1_R.json").read_text(encoding="utf-8"))
_st = pd.read_csv(FIX / "ts1_Stata.csv", float_precision="round_trip")
STATA = {
    str(k): g.sort_values("pos")["value"].to_numpy() for k, g in _st.groupby("item")
}
XY = pd.read_csv(FIX / "ts1_xy.csv", float_precision="round_trip")
FD = pd.read_csv(FIX / "ts1_fd.csv", float_precision="round_trip")
AR2 = pd.read_csv(FIX / "ts1_ar2.csv", float_precision="round_trip")["x"]
EXACT = 1e-10


# ------------------------------------------------------------ cross-spectrum

SPEC = {
    # spec.pgram(X, kernel = kernel("daniell", 4))
    "daniell9": dict(spans=9, kernel="daniell", fast=True),
    # spec.pgram(X, kernel = kernel("daniell", c(2, 3)), taper = 0,
    #            detrend = FALSE, demean = TRUE, fast = FALSE)
    "daniell57_notaper": dict(spans=[5, 7], kernel="daniell", taper=0, detrend="mean"),
    # spec.pgram(X, spans = c(5, 5))
    "moddaniell55": dict(spans=[5, 5], fast=True),
    # spec.pgram(X, spans = 3, fast = FALSE)
    "moddaniell3_slow": dict(spans=3),
}


@pytest.mark.parametrize("key", sorted(SPEC))
def test_cross_spectrum_matches_spec_pgram(key):
    ref = R["spec_pgram"][key]
    res = sp.cross_spectrum(XY, "x", "y", **SPEC[key])
    tab = res.table
    assert len(tab) == len(ref["freq"])
    for col in ("freq", "spec_x", "spec_y", "coherence"):
        np.testing.assert_allclose(tab[col].to_numpy(), ref[col], rtol=EXACT)
    gap = np.abs(tab["phase"].to_numpy() - np.asarray(ref["phase"]))
    gap = np.minimum(gap, 2 * np.pi - gap)  # +pi and -pi are the same angle
    assert gap.max() < EXACT
    assert res.df == pytest.approx(ref["df"], rel=EXACT)
    assert res.bandwidth == pytest.approx(ref["bandwidth"], rel=EXACT)


# --------------------------------------------------------------- Yule-Walker


def test_ar_yw_matches_r_ar():
    ref = R["ar_yw"]
    fit = sp.ar_yw(AR2)
    assert fit.order == ref["order"] and fit.order_max == ref["order_max"]
    np.testing.assert_allclose(fit.params.to_numpy(), ref["ar"], rtol=EXACT)
    assert fit.var_pred == pytest.approx(ref["var_pred"], rel=EXACT)
    assert fit.x_mean == pytest.approx(ref["x_mean"], rel=EXACT)
    # differences of AIC from the minimum: the selected order is exactly 0
    np.testing.assert_allclose(fit.aic.to_numpy(), ref["aic"], rtol=EXACT, atol=1e-9)
    np.testing.assert_allclose(fit.partial_acf, ref["partialacf"], rtol=EXACT)
    np.testing.assert_allclose(
        fit.vcov.to_numpy().ravel(), ref["asy_var_coef"], rtol=EXACT
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        np.sqrt(np.diag(np.reshape(ref["asy_var_coef"], (2, 2)))),
        rtol=EXACT,
    )
    pred = fit.predict(6)
    np.testing.assert_allclose(pred["forecast"], ref["pred"], rtol=EXACT)
    np.testing.assert_allclose(pred["se"], ref["pred_se"], rtol=EXACT)


def test_ar_yw_fixed_order_and_no_demeaning_match_r_ar():
    ref = R["ar_yw"]
    a3 = sp.ar_yw(AR2, order_max=3, aic=False)
    np.testing.assert_allclose(a3.params, ref["fixed3"]["ar"], rtol=EXACT)
    assert a3.var_pred == pytest.approx(ref["fixed3"]["var_pred"], rel=EXACT)
    np.testing.assert_allclose(
        a3.vcov.to_numpy().ravel(), ref["fixed3"]["asy_var_coef"], rtol=EXACT
    )
    a0 = sp.ar_yw(AR2, order_max=3, aic=False, demean=False)
    np.testing.assert_allclose(a0.params, ref["fixed3_nodemean"]["ar"], rtol=EXACT)
    assert a0.var_pred == pytest.approx(ref["fixed3_nodemean"]["var_pred"], rel=EXACT)


# ----------------------------------------------------------------------- GPH


@pytest.mark.parametrize(
    "key, col, power",
    [("y_05", "y", 0.5), ("y_08", "y", 0.8), ("z_05", "z", 0.5), ("z_065", "z", 0.65)],
)
def test_gph_matches_fracdiff_fdgph(key, col, power):
    ref = R["fdGPH"][key]
    res = sp.gph(FD[col], bandwidth=power)
    assert res.d == pytest.approx(ref["d"], rel=EXACT)
    assert res.se_asymptotic == pytest.approx(ref["sd_as"], rel=EXACT)
    # convention: fdGPH divides the residual sum of squares by m - 1, the
    # least-squares standard error (ours, and Stata gphudak) by m - 2
    m = res.m
    assert res.se_regression * np.sqrt((m - 2) / (m - 1)) == pytest.approx(
        ref["sd_reg"], rel=EXACT
    )


@pytest.mark.parametrize(
    "key, col, power",
    [
        ("gphudak_y_05", "y", 0.5),
        ("gphudak_z_05", "z", 0.5),
        ("gphudak_y_08", "y", 0.8),
    ],
)
def test_gph_matches_stata_gphudak(key, col, power):
    # gphudak v, powers(p): r(d), r(se), r(ase), r(t), r(p), r(nord)
    d, se, ase, t, p, nord = STATA[key]
    res = sp.gph(FD[col], bandwidth=power)
    assert res.d == pytest.approx(d, rel=EXACT)
    assert res.se_regression == pytest.approx(se, rel=EXACT)
    assert res.se_asymptotic == pytest.approx(ase, rel=EXACT)
    assert res.d / res.se_regression == pytest.approx(t, rel=EXACT)
    # Stata's count of ordinates includes one more than enter the regression
    assert res.m == int(nord) - 1


# -------------------------------------------------------------------- ARFIMA

ARFIMA = {
    # arfima y, ar(1)
    "arfima_y_ar1": ("y", dict(ar=1), ["const", "ar.L1", "d", "sigma2"]),
    # arfima z, ma(1)
    "arfima_z_ma1": ("z", dict(ma=1), ["const", "ma.L1", "d", "sigma2"]),
    # arfima z, noconstant
    "arfima_z_nocons": ("z", dict(trend="n"), ["d", "sigma2"]),
    # arfima z
    "arfima_z": ("z", dict(), ["const", "d", "sigma2"]),
}


@pytest.mark.parametrize("key", sorted(ARFIMA))
def test_arfima_exact_ml_matches_stata(key):
    col, kw, names = ARFIMA[key]
    res = sp.arfima(FD[col], **kw)
    assert res.log_likelihood == pytest.approx(STATA[f"{key}_ll"][0], rel=1e-8)
    np.testing.assert_allclose(
        res.params[names].to_numpy(), STATA[f"{key}_b"], rtol=0, atol=2e-6
    )
    np.testing.assert_allclose(res.se[names].to_numpy(), STATA[f"{key}_se"], rtol=5e-5)


def test_arfima_with_a_regressor_matches_stata():
    # arfima y t, ar(1): e(b) is t, _cons, ar, d, sigma2
    names = ["t", "const", "ar.L1", "d", "sigma2"]
    res = sp.arfima("y", ar=1, exog=["t"], data=FD)
    assert res.log_likelihood == pytest.approx(STATA["arfima_y_t_ar1_ll"][0], rel=1e-8)
    np.testing.assert_allclose(
        res.params[names].to_numpy(), STATA["arfima_y_t_ar1_b"], rtol=0, atol=2e-6
    )
    # d is 0.055 here and the AR root carries the persistence: the two
    # numerical Hessians agree to 2e-4 on ar and d (observed 1.9e-4 and
    # 2.1e-4), 2e-5 on the regression coefficients
    np.testing.assert_allclose(
        res.se[names].to_numpy(), STATA["arfima_y_t_ar1_se"], rtol=5e-4
    )
    np.testing.assert_allclose(
        res.se[["t", "const"]].to_numpy(), STATA["arfima_y_t_ar1_se"][:2], rtol=5e-5
    )


def test_arfima_1_d_1_matches_stata_where_it_is_identified():
    # arfima y, ar(1) ma(1): the MA coefficient is -0.003, so the AR and MA
    # polynomials nearly cancel and the likelihood is flat along that ridge
    names = ["const", "ar.L1", "ma.L1", "d", "sigma2"]
    res = sp.arfima(FD["y"], ar=1, ma=1)
    assert res.log_likelihood == pytest.approx(STATA["arfima_y_arma11_ll"][0], rel=1e-8)
    np.testing.assert_allclose(
        res.params[names].to_numpy(), STATA["arfima_y_arma11_b"], rtol=0, atol=2e-6
    )
    ours, ref = res.se[names].to_numpy(), STATA["arfima_y_arma11_se"]
    # mean and innovation variance are orthogonal to the ridge
    np.testing.assert_allclose(ours[[0, 4]], ref[[0, 4]], rtol=5e-5)
    # along the ridge the two numerical Hessians differ by 0.2% (ar), 0.7%
    # (ma) and 0.01% (d): a difference of differencing steps on a nearly
    # flat surface, not of the likelihood, whose maximum agrees to 1e-10
    np.testing.assert_allclose(ours[1:4], ref[1:4], rtol=1e-2)


@pytest.mark.parametrize("key, q", [("d0q0", 0), ("d0q1", 1)])
def test_arfima_whittle_matches_longmemo(key, q):
    # WhittleEst(z, model = "fARIMA", p = 0, q = q) reports H = d + 1/2
    ref = R["whittle"][key]
    coef, se = np.atleast_1d(ref["coef"]), np.atleast_1d(ref["se"])
    res = sp.arfima(FD["z"], ma=q, method="whittle")
    # longmemo's optim() stops about 1e-5 from the minimum of the criterion
    # (test_arfima_parity.py checks that ours is the lower of the two)
    assert res.params["d"] == pytest.approx(coef[0] - 0.5, abs=1e-4)
    # longmemo integrates the asymptotic covariance numerically; for
    # fractional noise ours is the closed form sqrt(6 / (pi^2 n)), from
    # which longmemo's value is 0.5% away
    assert res.se["d"] == pytest.approx(se[0], rel=1e-2)
    if q:
        assert res.params["ma.L1"] == pytest.approx(coef[1], abs=1e-4)
        assert res.se["ma.L1"] == pytest.approx(se[1], rel=1e-2)
    else:
        assert res.se["d"] == pytest.approx(
            np.sqrt(6.0 / (np.pi**2 * len(FD))), rel=1e-9
        )


def test_reference_versions_are_recorded():
    assert {"R", "fracdiff", "longmemo"} <= set(R["versions"])
    assert STATA["version"][0] == 18
