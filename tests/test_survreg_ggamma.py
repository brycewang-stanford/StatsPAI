"""``sp.survreg``: the generalized gamma family and ancillary covariates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.survival._families import family_parts


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(12)
    n = 500
    x, z = rng.normal(size=n), rng.integers(0, 2, n)
    # gamma durations with shape 2: kappa = sigma = 1 / sqrt(2)
    t = np.exp(0.4 * x) * rng.gamma(2.0, 0.5, n)
    return pd.DataFrame(
        {"t": np.minimum(t, 2.5), "d": (t < 2.5).astype(int), "x": x, "z": z}
    )


@pytest.mark.parametrize("kappa", [-1.3, -1e-4, 0.0, 1e-4, 0.4, 2.5])
def test_density_and_survivor_are_a_distribution(kappa):
    """S(t) is the tail integral of f for either sign of kappa, through the
    lognormal limit."""
    anc = (np.log(0.7), kappa)

    def parts(t):
        out = family_parts("ggamma", "aft", np.array([t]), np.array([0.3]), anc)
        return float(out[0][0]), float(out[1][0])

    for t in (0.2, 1.1, 4.0):
        # in log t, where the integrand decays smoothly at both ends
        area = integrate.quad(
            lambda w: np.exp(parts(np.exp(w))[0] + w), np.log(t), 60, limit=300
        )[0]
        assert np.exp(parts(t)[1]) == pytest.approx(area, rel=1e-8)


def test_gamma_special_case():
    """kappa = sigma is the gamma density with shape 1 / sigma^2."""
    sigma, eta, t = 0.6, 0.2, np.array([0.3, 1.0, 5.0])
    log_f, log_S = family_parts(
        "ggamma", "aft", t, np.full(3, eta), (np.log(sigma), sigma)
    )
    a = 1 / sigma**2
    scale = np.exp(eta) / a
    want = (a - 1) * np.log(t / scale) - t / scale - np.log(scale) - special.gammaln(a)
    np.testing.assert_allclose(log_f, want, rtol=1e-12)
    np.testing.assert_allclose(
        np.exp(log_S), special.gammaincc(a, t / scale), rtol=1e-12
    )


def test_nests_weibull_and_lognormal(data):
    full = sp.survreg("t ~ x", data=data, event="d", dist="ggamma")
    assert full.model_info["converged"]
    for dist in ("weibull", "lognormal"):
        part = sp.survreg("t ~ x", data=data, event="d", dist=dist)
        assert full.model_info["ll"] >= part.model_info["ll"]
    # truth 0.707 for both, within 4 standard errors
    assert abs(full.params["kappa"] - 0.5**0.5) < 4 * full.std_errors["kappa"]
    assert full.std_errors["kappa"] < 0.5


def test_ancillary_dummy_equals_separate_models(data):
    """With the dummy in every equation the likelihood splits by group."""
    d = data.assign(xz=data["x"] * data["z"])
    joint = sp.survreg(
        "t ~ x + z + xz", data=d, event="d", dist="lognormal", ancillary=["z"]
    )
    parts = [
        sp.survreg("t ~ x", data=d[d["z"] == k], event="d", dist="lognormal")
        for k in (0, 1)
    ]
    ll = sum(p.model_info["ll"] for p in parts)
    assert joint.model_info["ll"] == pytest.approx(ll, rel=1e-10)
    assert joint.params["log(sigma):_cons"] == pytest.approx(
        parts[0].params["log(sigma)"], abs=1e-6
    )
    gap = parts[1].params["log(sigma)"] - parts[0].params["log(sigma)"]
    assert joint.params["log(sigma):z"] == pytest.approx(gap, abs=1e-6)


def test_lognormal_frailty_is_mestreg(data):
    d = data.assign(g=np.arange(len(data)) // 5)
    d["t"] *= np.exp(np.random.default_rng(1).normal(0, 0.6, 100))[d["g"]]
    a = sp.survreg("t ~ x", data=d, event="d", shared="g", frailty="lognormal")
    b = sp.mestreg("t ~ x", data=d, event="d", group="g", metric="aft")
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    with pytest.raises(MethodIncompatibility, match="without shared="):
        sp.survreg("t ~ x", data=d, event="d", frailty="lognormal")


def test_errors(data):
    with pytest.raises(MethodIncompatibility, match="no ancillary parameter"):
        sp.survreg("t ~ x", data=data, event="d", dist="exponential", ancillary=["z"])
    with pytest.raises(MethodIncompatibility, match="no ancillary parameter"):
        sp.survreg("t ~ x", data=data, event="d", ancillary2=["z"])
    with pytest.raises(MethodIncompatibility, match="proportional-hazards form"):
        sp.survreg("t ~ x", data=data, event="d", dist="ggamma", metric="ph")


@pytest.mark.parametrize(
    "kappa, mean",
    [
        (2.0, 0.66501040466877846),
        (0.5, 1.1163707371209765),
        (1e-2, 1.3704866732954217),
        (1e-4, 1.3770609320301057),
        (1e-6, 1.3771270959703783),
        (-1e-5, 1.377134448038994),
        (-0.4, 1.7507002801120448),
        (0.0, np.exp(0.32)),  # the lognormal
    ],
)
def test_ggamma_mean_keeps_its_digits_near_the_lognormal(kappa, mean):
    """60-digit values of exp(lnG(a + s/k) - lnG(a) - (s/k) ln a), a = k^-2,
    s = 0.8. Written that way in double precision it loses them near k = 0."""
    from statspai.survival._families import distribution_summary

    out = distribution_summary(
        "ggamma", "aft", np.zeros(1), (np.log(0.8), np.array(kappa))
    )
    assert out["mean"][0] == pytest.approx(mean, rel=1e-13)
