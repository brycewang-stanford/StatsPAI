"""Theoretical ARMA and VAR quantities against R, from a frozen fixture.

``sp.arma_to_ma``, ``sp.arma_to_ar``, ``sp.arma_acf`` and ``sp.arma_roots``
against R ``stats`` (``ARMAtoMA``, ``ARMAacf``, ``polyroot``),
``sp.arma_spectrum`` against ``astsa::arma.spec`` and ``TSA::ARMAspec``,
``sp.var_autocov`` against ``MTS::VARMAcov``. The reference numbers are in
``_fixtures/ts1_R.json``, written by ``_fixtures/_generate_ts1_R.R`` with 17
significant digits and the package versions; no R is needed here.

Tolerances. Every quantity is a closed form or a finite recursion on the
same coefficients, so the two sides differ by rounding only: 1e-12
(observed below 1e-13). ``MTS::VARMAcov`` sums a truncated MA(infinity)
series (800 terms in the generator) where StatsPAI solves the Lyapunov
equation; with roots of modulus at most 0.71 the truncation error is far
below rounding.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "ts1_R.json").read_text(encoding="utf-8"))
TOL = 1e-12
MODELS = sorted(R["arma"])


def _coefs(name: str):
    m = R["arma"][name]
    ar = list(np.atleast_1d(m["ar"]).astype(float))
    ma = list(np.atleast_1d(m["ma"]).astype(float))
    return m, (ar or None), (ma or None)


@pytest.mark.parametrize("name", MODELS)
def test_psi_weights_match_r_armatoma(name):
    m, ar, ma = _coefs(name)
    psi = sp.arma_to_ma(ar, ma, lag_max=12)
    assert list(psi.index) == list(range(1, 13))
    np.testing.assert_allclose(psi.to_numpy(), m["psi"], rtol=0, atol=TOL)


@pytest.mark.parametrize("name", MODELS)
def test_pi_weights_match_r_armatoma_of_the_inverted_model(name):
    # R has no ARMAtoAR; the pi weights are minus the psi weights of the
    # model with the two polynomials exchanged
    m, ar, ma = _coefs(name)
    pi = sp.arma_to_ar(ar, ma, lag_max=12)
    np.testing.assert_allclose(pi.to_numpy(), m["pi"], rtol=0, atol=TOL)


@pytest.mark.parametrize("name", MODELS)
def test_acf_and_pacf_match_r_armaacf(name):
    m, ar, ma = _coefs(name)
    acf = sp.arma_acf(ar, ma, lag_max=12)
    assert list(acf.index) == list(range(13))
    np.testing.assert_allclose(acf.to_numpy(), m["acf"], rtol=0, atol=TOL)
    pacf = sp.arma_acf(ar, ma, lag_max=12, pacf=True)
    assert list(pacf.index) == list(range(1, 13))
    np.testing.assert_allclose(pacf.to_numpy(), m["pacf"], rtol=0, atol=TOL)


def _sorted_roots(re, im):
    z = np.atleast_1d(np.asarray(re, float)) + 1j * np.atleast_1d(np.asarray(im, float))
    # modulus, then imaginary part: a conjugate pair keeps a fixed order
    return np.array(sorted(z, key=lambda v: (round(abs(v), 9), round(v.imag, 9))))


@pytest.mark.parametrize("name", MODELS)
def test_roots_match_r_polyroot(name):
    m, ar, ma = _coefs(name)
    out = sp.arma_roots(ar, ma)
    for poly, coef in (("ar", ar), ("ma", ma)):
        part = out[out["polynomial"] == poly]
        if coef is None:
            assert part.empty
            continue
        ours = _sorted_roots(part["real"], part["imag"])
        ref = _sorted_roots(m[f"{poly}_root_re"], m[f"{poly}_root_im"])
        np.testing.assert_allclose(ours, ref, rtol=0, atol=TOL)
        np.testing.assert_allclose(
            np.sort(part["modulus"]),
            np.sort(np.atleast_1d(m[f"{poly}_root_mod"])),
            rtol=0,
            atol=TOL,
        )
    # every model in the fixture has its roots outside the unit circle
    assert out.attrs["stationary"] and out.attrs["invertible"]


@pytest.mark.parametrize(
    "key, kw",
    [
        # astsa::arma.spec(ar = c(1, -.9), ma = .5, var.noise = 2, n.freq = 9)
        ("astsa_arma21", dict(ar=[1, -0.9], ma=[0.5], sigma2=2, n_freq=9)),
        # astsa::arma.spec(ar = .7, var.noise = 1, n.freq = 6)
        ("astsa_ar1", dict(ar=[0.7], sigma2=1, n_freq=6)),
        # astsa::arma.spec(ma = c(.5, -.4), var.noise = .5, n.freq = 6)
        ("astsa_ma2", dict(ma=[0.5, -0.4], sigma2=0.5, n_freq=6)),
        # TSA::ARMAspec(list(ar = .5, ma = -.3, seasonal = list(sar = .4,
        #   period = 4), sigma2 = 1.5), freq = seq(0, .5, .05)); the seasonal
        # model multiplied out: (1 - .5B)(1 - .4B^4) = 1 - .5B - .4B^4 + .2B^5
        (
            "tsa_seasonal",
            dict(ar=[0.5, 0, 0, 0.4, -0.2], ma=[-0.3], sigma2=1.5, n_freq=11),
        ),
    ],
)
def test_spectrum_matches_astsa_and_tsa(key, kw):
    ref = R["spectrum"][key]
    tab = sp.arma_spectrum(**kw)
    np.testing.assert_allclose(tab["freq"], ref["freq"], rtol=0, atol=1e-15)
    np.testing.assert_allclose(tab["spectrum"], ref["spec"], rtol=TOL)


@pytest.mark.parametrize("key, k", [("var2", 2), ("var1_k3", 3)])
def test_var_autocovariances_match_mts_varmacov(key, k):
    ref = R["varmacov"][key]
    phi = np.asarray(ref["phi"], float).reshape(k, -1, order="F")  # K x Kp
    sigma = np.asarray(ref["sigma"], float).reshape(k, k, order="F")
    auto = np.asarray(ref["autocov"], float).reshape(ref["dim"], order="F")
    lags = auto.shape[1] // k - 1
    gamma = sp.var_autocov(phi, sigma, lags=lags)
    for lag in range(lags + 1):
        np.testing.assert_allclose(
            gamma[lag].to_numpy(), auto[:, k * lag : k * (lag + 1)], rtol=TOL
        )


def test_reference_versions_are_recorded():
    assert {"R", "stats", "astsa", "TSA", "MTS"} <= set(R["versions"])
