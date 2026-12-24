"""R side of the count models that were first compared with Stata.

Reference: VGAM 1.1-14 (``vglm`` with ``pospoisson``, ``gaitdpoisson``,
``posnegbinomial``, ``negbinomial``, ``cens.poisson``, ``genpoisson1``),
pscl ``zeroinfl``, MASS ``glm.nb``, bivpois ``bp.mle`` and GJRM ``gjrm``.
``_fixtures/_generate_side_s3_counts.R`` writes ``side_s3_counts_R.json``.

Each case has up to two references:

* ``pkg``: the package's own estimates and log-likelihood;
* ``ml``: the maximum of the likelihood written with the package's density
  (VGAM ``dgaitdpois`` / ``dgaitdnbinom`` / ``dgenpois0``, gamlss.dist
  ``dNBF`` / ``dPIG``, bivpois ``dbp``), found by Newton steps, with
  standard errors from the observed information, robust and clustered.
  VGAM reports expected-information standard errors, Stata and we the
  observed ones, so the standard errors are compared here.

Estimates are compared in standard errors (1e-6 of one), standard errors at
1e-6 relative and log-likelihoods at 1e-10 relative.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "side_s3_counts_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ldv():
    return pd.read_csv(FIX / "pc_regression_ldv.csv")


@pytest.fixture(scope="module")
def counts():
    return pd.read_csv(FIX / "b7_count_data.csv")


def close(ours, ref, rtol=1e-6, atol=0.0):
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def _ll(fit):
    d = fit.diagnostics
    return d.get("Log-Likelihood", d.get("log_likelihood", fit.model_info.get("ll")))


def _compare(fit, key, names, se="se", tol=1e-6):
    ref = R[key]
    b = fit.params[names].to_numpy()
    s = fit.std_errors[names].to_numpy()
    if "ml" in ref:
        ml = ref["ml"]
        close((b - np.array(ml["b"])) / s, np.zeros(len(b)), atol=tol)
        close(s, ml[se], rtol=tol)
        close(_ll(fit), ml["ll"], rtol=1e-10)
    if "pkg" in ref:
        close((b - np.array(ref["pkg"]["b"])) / s, np.zeros(len(b)), atol=tol)
        close(_ll(fit), ref["pkg"]["ll"], rtol=1e-10)


VCE = [({}, "se"), ({"vce": "robust"}, "se_robust"), ({"cluster": True}, "se_cluster")]


def _kw(kw, column):
    return {"cluster": column} if "cluster" in kw else kw


@pytest.mark.parametrize("kw, se", VCE)
def test_tpoisson_matches_vgam(ldv, kw, se):
    d, x = ldv[ldv["cnt"] > 0], ["x1", "x2"]
    fit = sp.tpoisson(d, y="cnt", x=x, **_kw(kw, "g"))
    _compare(fit, "tpoisson", [*x, "Intercept"], se)
    if not kw:
        d = ldv[ldv["cnt"] > 1]
        fit = sp.tpoisson(d, y="cnt", x=x, ll=1)
        _compare(fit, "tpoisson_ll1", [*x, "Intercept"])


@pytest.mark.parametrize("kw, se", VCE)
def test_tnbreg_matches_vgam(ldv, kw, se):
    d, x = ldv[ldv["cnt"] > 0], ["x1", "x2"]
    fit = sp.tnbreg(d, y="cnt", x=x, **_kw(kw, "g"))
    _compare(fit, "tnbreg", [*x, "Intercept", "lnalpha"], se)
    fit = sp.tnbreg(d, y="cnt", x=x, dispersion="constant", **_kw(kw, "g"))
    _compare(fit, "tnbreg_constant", [*x, "Intercept", "lndelta"], se)


F = "x1 + x2"
X = ["Intercept", "x1", "x2"]


@pytest.mark.parametrize("kw, se", VCE)
def test_gnbreg_matches_vgam(counts, kw, se):
    fit = sp.gnbreg(f"yg ~ {F}", data=counts, lnalpha=["z1"], **_kw(kw, "id"))
    names = [*X, "lnalpha:Intercept", "lnalpha:z1"]
    _compare(fit, "gnbreg", names, se)


def test_cpoisson_matches_vgam(counts):
    _compare(sp.cpoisson(f"y ~ {F}", data=counts, ul=5), "cpoisson_ul", X)
    fit = sp.cpoisson(f"y ~ {F}", data=counts, ul=5, cluster="id")
    _compare(fit, "cpoisson_ul", X, "se_cluster")
    _compare(sp.cpoisson(f"y ~ {F}", data=counts, ll=1), "cpoisson_ll", X)


@pytest.mark.parametrize("kw, se", VCE)
def test_gpoisson_matches_vgam(counts, kw, se):
    fit = sp.gpoisson(f"y ~ {F}", data=counts, **_kw(kw, "id"))
    _compare(fit, "gpoisson", [*X, "atanhdelta"], se)
    if not kw:
        fit = sp.gpoisson(f"yz ~ {F}", data=counts, inflate=["z1"])
        names = [*X, "atanhdelta", "inflate:Intercept", "inflate:z1"]
        _compare(fit, "zigp", names)


@pytest.mark.parametrize(
    "key, y, opts, more",
    [
        ("nb2", "y", {"dist": "nb2"}, ["lnalpha"]),
        ("nb1", "y", {"dist": "nb1"}, ["lndelta"]),
        ("nbp", "y", {"dist": "nbp"}, ["P", "lntheta"]),
        ("pig", "y", {"dist": "pig"}, ["lnalpha"]),
        (
            "zinb",
            "yz",
            {"dist": "nb2", "inflate": ["z1"]},
            ["lnalpha", "inflate:Intercept", "inflate:z1"],
        ),
    ],
)
def test_count_reg_matches_r_densities(counts, key, y, opts, more):
    fit = sp.count_reg(f"{y} ~ {F}", data=counts, **opts)
    _compare(fit, key, [*X, *more])
    fit = sp.count_reg(f"{y} ~ {F}", data=counts, cluster="id", **opts)
    _compare(fit, key, [*X, *more], "se_cluster")


JOINT = [f"{b}:{v}" for b in ("b1", "b2") for v in X]


def test_bipoisson_matches_bivpois(counts):
    fit = sp.bipoisson(f"b1 ~ {F}", f"b2 ~ {F}", data=counts)
    _compare(fit, "bipoisson", [*JOINT, "lnshock"])
    fit = sp.bipoisson(f"b1 ~ {F}", f"b2 ~ {F}", data=counts, cluster="id")
    _compare(fit, "bipoisson", [*JOINT, "lnshock"], "se_cluster")
    # bp.mle has no regressors
    fit = sp.bipoisson("b1 ~ 1", "b2 ~ 1", data=counts)
    ref = R["bipoisson_const"]["pkg"]
    close(np.exp(fit.params), ref["lambda"])
    close(_ll(fit), ref["ll"], rtol=1e-10)


@pytest.mark.parametrize(
    "copula, key, name",
    [
        ("normal", "N", "atanhrho"),
        ("frank", "F", "theta"),
        ("clayton", "C0", "lnthetap1"),
    ],
)
def test_bivariate_count_matches_gjrm(counts, copula, key, name):
    """gjrm stops at its default tolerance, up to 3e-4 of a standard error
    short of the maximum: the likelihood at its estimates is below that of
    the same rectangle probabilities maximised by Newton steps, where we are
    too."""
    fit = sp.bivariate_count(
        f"b1 ~ {F}", f"b2 ~ {F}", data=counts, model="copula", copula=copula
    )
    ml, pkg = R[f"copula_{key}"]["ml"], R[f"copula_{key}"]["pkg"]
    b, s = fit.params[[*JOINT, name]].to_numpy(), fit.std_errors[[*JOINT, name]]
    best, want = np.array(ml["b"]), np.array(ml["se"])
    near, stat = np.array(pkg["b"]), np.array(pkg["se"])
    if copula == "clayton":  # ln(theta) in gjrm, ln(1 + theta) here
        for v, e in ((best, want), (near, stat)):
            theta = np.exp(v[6])
            v[6], e[6] = np.log1p(theta), e[6] * theta / (1 + theta)
    close((b - best) / want, np.zeros(7), atol=1e-6)
    close(s, want)
    close(_ll(fit), ml["ll"], rtol=1e-12)
    assert R[f"copula_{key}"]["ll_at_pkg"] < ml["ll"]
    # with the normal copula gjrm's own bivariate normal probabilities add
    # 1e-4 to the log-likelihood it reports
    close(pkg["ll"], ml["ll"], rtol=1e-7 if key == "N" else 1e-10)
    close((b - near) / want, np.zeros(7), atol=5e-4)
    close(s, stat, rtol=2e-5)
