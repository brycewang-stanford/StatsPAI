"""Which optimiser stops short in ``test_mixed_residuals_parity.py``.

There ``sp.mixed`` agrees with Stata 18 ``mixed`` (at tolerance 1e-12) and R
``nlme`` to 1e-6 in the fixed effects and their standard errors, but only to
4e-5 in some covariance parameters. ``_normal_mixed.py`` writes the likelihood
out with dense covariance matrices. At the reference's estimates it returns
the reference's own log-likelihood, with a score that is not zero; Newton
steps from there lead to our estimates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._exact_derivs import gradient, hessian, maximise, scores
from ._normal_mixed import Model, ar, lag

FIX = Path(__file__).parent / "_fixtures"
TERMS = ["_cons", "x", "t"]


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "mixed_residuals_data.csv")
    d["sch"] = np.ceil(d["id"] / 4).astype(int)
    d["nobs"] = d.groupby("id")["id"].transform("size")
    return d


def _ref(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def _same(p, column):
    return p[column][:, :, None] == p[column][:, None, :]


def _ar(order):
    def cov(v, p):
        out = np.exp(2 * v[-order - 1]) * ar(v[-order:], lag(p))
        return out + (np.exp(2 * v[0]) if len(v) > order + 1 else 0)

    return cov


def _toeplitz(v, p):
    rho = np.concatenate([[1.0], np.tanh(v[1:]), np.zeros(8 - len(v))])
    return np.exp(2 * v[0]) * rho[lag(p)]


def _exponential(v, p):
    gap = np.abs(p["tm"][:, :, None] - p["tm"][:, None, :])
    return np.exp(2 * v[0]) + np.exp(2 * v[1]) / (1 + np.exp(-v[2])) ** gap


def _banded(order, groups=1):
    """Stata's order: ``lnsig_e``; per group the log sd ratio of wave 1 (not
    in the first group), then per wave its atanh correlations and the ratio
    of the next wave."""

    def cov(v, p):
        waves, k, blocks = 7, 1, []
        for j in range(groups):
            ratio, at = [v[k] if j else 0.0], {}
            k += 1 if j else 0
            for w in range(waves):
                for m in range(w + 1, min(w + order, waves - 1) + 1):
                    at[w, m] = v[k]
                    k += 1
                if w + 1 < waves:
                    ratio.append(v[k])
                    k += 1
            sd = np.exp(v[0] + np.array(ratio))
            C = np.diag(sd**2)
            for (a, b), z in at.items():
                C[a, b] = C[b, a] = np.tanh(z) * sd[a] * sd[b]
            blocks.append(C)
        wave = np.maximum(p["t"].astype(int) - 1, 0)
        which = p["g"][:, 0].astype(int) if groups > 1 else 0 * wave[:, 0]
        return np.stack(blocks)[
            which[:, None, None], wave[:, :, None], wave[:, None, :]
        ]

    return cov


def _nested(v, p):
    child = np.exp(2 * v[-2])
    if len(v) == 4:
        child = child + np.exp(2 * v[1]) * p["t"][:, :, None] * p["t"][:, None, :]
    return (
        np.exp(2 * v[0])
        + child * _same(p, "id")
        + np.exp(2 * v[-1]) * np.eye(p["id"].shape[1])
    )


T = dict(residuals_time="t")
FREE = dict(residuals_time="t", noconstant=True)
STATA = {
    "ar2": ("y", _ar(2), dict(residuals="ar", residuals_order=2, **T)),
    "ar2_reml": (
        "y",
        _ar(2),
        dict(residuals="ar", residuals_order=2, method="reml", **T),
    ),
    "ar3_n4": ("y", _ar(3), dict(residuals="ar", residuals_order=3, **FREE)),
    "toepall": ("y", _toeplitz, dict(residuals="toeplitz", **FREE)),
    "expo_re": (
        "y",
        _exponential,
        dict(residuals="exponential", residuals_time="tm"),
    ),
    "band2": ("yma", _banded(2), dict(residuals="banded", residuals_order=2, **FREE)),
    "band1_by": (
        "yma",
        _banded(1, groups=2),
        dict(residuals="banded", residuals_order=1, residuals_by="g", **FREE),
    ),
    "nest_rob": ("y", _nested, dict(group=["sch", "id"], vce="robust")),
    "nest_slope_rob": (
        "y",
        _nested,
        dict(group=["sch", "id"], x_random=["t"], cov_type="diagonal", vce="robust"),
    ),
}


def _natural(spec, v):
    """The names and values ``sp.mixed`` reports for Stata's ``v``."""
    if spec.startswith("ar"):
        order = 3 if spec.startswith("ar3") else 2
        out = {f"phi{k + 1}(Residual)": v[k - order] for k in range(order)}
        out["var(Residual)"] = np.exp(2 * v[-order - 1])
        if len(v) > order + 1:
            out["var(_cons|id)"] = np.exp(2 * v[0])
        return out
    if spec == "toepall":
        s2 = np.exp(2 * v[0])
        out = {f"cov{k}(Residual)": s2 * np.tanh(v[k]) for k in range(1, len(v))}
        return {"var(Residual)": s2, **out}
    if spec == "expo_re":
        return {
            "var(_cons|id)": np.exp(2 * v[0]),
            "var(Residual)": np.exp(2 * v[1]),
            "rho(Residual)": 1 / (1 + np.exp(-v[2])),
        }
    if spec.startswith("nest"):
        names = ["var(_cons|sch)", "var(_cons|id)", "var(Residual)"]
        if len(v) == 4:
            names.insert(1, "var(t|id)")
        return dict(zip(names, np.exp(2 * v)))
    return {}


def _stops_short(m, v, ll):
    """The reference's likelihood is ``m`` at ``v``, where its score is not
    zero. Returns the maximum."""
    assert m.profile(v) == pytest.approx(ll, abs=1e-10)
    top = maximise(m.profile, v)
    assert np.abs(gradient(m.profile, v)).max() > 1e-6
    assert np.abs(gradient(m.profile, top)).max() < 1e-9
    assert np.abs(top - v).max() > 5e-8
    return top


@pytest.mark.parametrize("spec", list(STATA))
def test_our_estimates_are_the_maximum_and_statas_lead_there(data, spec):
    y, cov, opts = STATA[spec]
    ref = _ref("mixed_residuals_Stata.json")[spec]
    d = data[data["nobs"] >= 4] if spec == "ar3_n4" else data
    opts = dict(opts)
    method, group = opts.pop("method", "ml"), opts.pop("group", "id")
    top_group = group if isinstance(group, str) else group[0]
    m = Model(d, y, top_group, cov, reml=method == "reml")
    v = np.array([b for k, b in ref["b"].items() if not k.startswith(f"{y}:")])
    top = _stops_short(m, v, ref["ll"])
    fit = sp.mixed(d, y, ["x", "t"], group, method=method, **opts)
    beta, info = m.beta(top)
    np.testing.assert_allclose(fit.fixed_effects[TERMS], beta, rtol=2e-7)
    assert fit.log_likelihood == pytest.approx(m.profile(top), abs=1e-10)
    for name, value in _natural(spec, top).items():
        # the flattest one, a variance next to zero, is within 1e-7 of its SE
        flat = 1e-7 * fit.variance_components_se[name]
        got = fit.variance_components[name]
        # (rounding alone moves the REML AR(2) variance by 1.6e-6)
        rel = 5e-6 if spec == "ar2_reml" else 5e-7
        assert got == pytest.approx(value, rel=rel, abs=flat), name
    if "vce" not in opts:
        se = np.sqrt(np.diag(np.linalg.inv(info)))
        np.testing.assert_allclose(fit.std_errors[TERMS], se, rtol=1e-7)


@pytest.mark.parametrize("spec", ["nest_rob", "nest_slope_rob"])
def test_robust_standard_errors_of_the_variances(data, spec):
    """The sandwich on exact derivatives: equal to ours at the maximum, and
    to Stata's at the point where Stata stopped."""
    _, cov, opts = STATA[spec]
    ref = _ref("mixed_residuals_Stata.json")[spec]
    m = Model(data, "y", "sch", cov)
    names = [k for k in ref["b"] if not k.startswith("y:")]
    v = np.array([ref["b"][k] for k in names])

    def robust(v):
        theta = np.r_[m.beta(v)[0], v]
        S = scores(m.terms, theta)[:, 3:]
        A = np.linalg.inv(hessian(m.profile, v))
        return np.sqrt(np.diag(A @ S.T @ S @ A) * len(S) / (len(S) - 1))

    np.testing.assert_allclose([ref["se"][k] for k in names], robust(v), rtol=1e-6)
    top = maximise(m.profile, v)
    opts = dict(opts)
    fit = sp.mixed(data, "y", ["x", "t"], opts.pop("group"), method="ml", **opts)
    value, se = fit.variance_components, fit.variance_components_se
    ours = [se[k] / value[k] / 2 for k in _natural(spec, top)]  # of ln(sd)
    np.testing.assert_allclose(ours, robust(top), rtol=2e-7)


@pytest.mark.parametrize("method", ["ML", "REML"])
@pytest.mark.parametrize("spec", ["rs", "ar1"])
def test_nlme_stops_short(data, spec, method):
    ref = _ref("mixed_hetero_R.json")[f"{spec}_{method}"]
    opts = dict(residual_covariates=["z"])
    if spec == "rs":  # G by its elements: lme's covariance is unrestricted
        opts["x_random"] = ["t"]
        v = np.array([ref["lnsigma0"], ref["gamma"], *ref["G"]])
    else:
        opts.update(residuals="ar1", residuals_time="t")
        v = np.array([ref["lnsigma0"], ref["gamma"], ref["G"], ref["rho"]])

    def cov(v, p):
        sd = np.exp(v[0] + v[1] * p["z"])
        t, on = p["t"], np.eye(p["t"].shape[1])
        if spec == "ar1":
            r = np.concatenate([[1.0], np.cumprod(np.repeat(v[3], 7))])
            return v[2] + sd[:, :, None] * sd[:, None, :] * r[lag(p)]
        between = v[2] + v[3] * (t[:, :, None] + t[:, None, :])
        between = between + v[4] * t[:, :, None] * t[:, None, :]
        return between + sd[:, :, None] * sd[:, None, :] * on

    m = Model(data, "yhet", "id", cov, reml=method == "REML")
    top = _stops_short(m, v, ref["ll"])
    fit = sp.mixed(data, "yhet", ["x", "t"], "id", method=method.lower(), **opts)
    beta, info = m.beta(top)
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    np.testing.assert_allclose(fit.fixed_effects[TERMS], beta, rtol=2e-7)
    np.testing.assert_allclose(fit.std_errors[TERMS], se, rtol=1e-7)
    vc = fit.variance_components
    ours = [vc["lnsigma(_cons)"], vc["lnsigma(z)"]]
    if spec == "ar1":
        ours.append(vc["rho(Residual)"])
        top = np.delete(top, 2)
    np.testing.assert_allclose(ours, top[: len(ours)], rtol=0, atol=5e-9)
