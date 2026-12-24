"""``sp.mestreg`` against Stata 18 ``mestreg`` and R ``parfm``.

Fixtures (``_fixtures/``): ``survival_models_data.csv`` (398 synthetic rows
in 60 groups), ``mestreg_stata.csv`` (Stata, tolerances 1e-11) and
``mestreg_parfm.json`` (delayed entry, which Stata's mestreg refuses).

At the same number of quadrature points both sides evaluate the same rule
with one level of random effects, so few points are as good a comparison as
many. Two exceptions: with two nested levels the nodes of the inner level
are placed differently, and the two sides meet as the points increase
(2e-5 at 7, 5e-9 at 15); and Stata's Laplace standard errors are not the
curvature of its Laplace likelihood (see ``test_laplace``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._exact_derivs import hessian, maximise

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "mestreg_stata.csv")


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "survival_models_data.csv")


def _fit(data, spec):
    dist, metric, kind, rule = spec.split("_")
    kw = {"group": "g", "intpoints": 25}
    if rule[:2] in ("mv", "mc"):
        kw["intpoints"] = int(rule[2:])
        if rule[:2] == "mc":
            kw["intmethod"] = "mcaghermite"
    elif rule == "laplace":
        kw["intmethod"] = "laplace"
    elif rule == "robust":
        kw["vce"] = "robust"
    else:
        kw["cluster"] = "sup"
    formula, event = "t ~ x1 + x2", "e"
    if kind.startswith("rs"):
        kw["x_random"] = ["x1"]
        kw["cov_type"] = "diagonal" if kind == "rsind" else "unstructured"
    if kind == "nested":
        formula, event, kw["group"] = "t2 ~ x1", "e2", ["sup", "g"]
    return sp.mestreg(formula, data=data, event=event, dist=dist, metric=metric, **kw)


def _pairs(fit, spec):
    """``(term, ours, Stata's, our se, Stata's se)``."""
    dist, metric = spec.split("_")[:2]
    want = REF[REF["spec"] == spec]
    b = want[want["stat"] == "b"].set_index("term")["value"].astype(float)
    se = want[want["stat"] == "se"].set_index("term")["value"].astype(float)
    for term in b.index:
        name = term.split(":", 1)[-1].strip("/").replace(";", ",")
        if name.startswith(("var", "cov")):
            est, s = fit.variance_components.loc[name, ["estimate", "se"]]
        else:
            sign = 1.0
            if name == "logs":
                name = "log(s)" if dist == "gamma" else "log(sigma)"
            elif name == "ln_p" and metric == "aft":
                name, sign = "log(sigma)", -1.0
            est, s = sign * fit.params[name], fit.std_errors[name]
        yield term, est, b[term], s, se[term]


SPECS = [s for s in REF["spec"].unique() if "laplace" not in s]


@pytest.mark.parametrize("spec", SPECS)
def test_stata(spec, data):
    fit = _fit(data, spec)
    assert fit.model_info["converged"]
    # observed: 5e-8 or better; the nested rule at 7 points is another rule
    tol_b, tol_se = (5e-5, 5e-4) if spec.endswith("nested_mv7") else (1e-7, 1e-7)
    for term, est, b, s, se in _pairs(fit, spec):
        assert est == pytest.approx(b, rel=tol_b), term
        assert s == pytest.approx(se, rel=tol_se), term
    ll = float(REF[(REF["spec"] == spec) & (REF["stat"] == "ll")]["value"].iloc[0])
    assert fit.model_info["ll"] == pytest.approx(
        ll, rel=1e-7 if tol_b > 1e-6 else 1e-11
    )


def _laplace(data, entry=False):
    """The Weibull model with a normal intercept by the Laplace
    approximation, written out: ``v`` holds the coefficients of x1, x2 and the
    constant, ``ln_p`` and the log variance."""
    codes = pd.factorize(data["g"])[0]
    G = np.eye(codes.max() + 1)[codes]
    X, e = data[["x1", "x2"]].to_numpy(), data["e"].to_numpy(float)
    log_t, t0 = np.log(data["t"].to_numpy()), data["t0"].to_numpy()

    def integral(A, D, s2):
        u = np.zeros(A.size, dtype=A.dtype)
        for _ in range(60):  # the mode, to rounding
            q = np.exp(u) * A
            u = u + (D - q - u / s2) / (q + 1 / s2)
        q = np.exp(u) * A
        return (D * u - q - u * u / 2 / s2 - 0.5 * np.log(1 + s2 * q)).sum()

    def loglik(v):
        p, eta, s2 = np.exp(v[3]), X @ v[:2] + v[2], np.exp(v[4])
        out = (e * (eta + v[3] + (p - 1) * log_t)).sum()
        out = out + integral(G.T @ np.exp(eta + p * log_t), G.T @ e, s2)
        if entry:  # the survival to t0 is conditioned on
            before = np.where(t0 > 0, np.exp(eta) * np.maximum(t0, 1e-300) ** p, 0)
            out = out - integral(G.T @ before, 0 * (G.T @ e), s2)
        return out

    return loglik


def _theta(fit):
    return np.r_[
        fit.params[["x1", "x2", "_cons", "ln_p"]],
        np.log(fit.variance_components["estimate"].iloc[0]),
    ]


def test_laplace_is_exact_and_the_references_stop_short(data):
    """Our estimates maximise the likelihood written out above to rounding,
    and our standard errors are those of its exact Hessian. Stata's and
    parfm's estimates lead there by Newton steps. Stata's likelihood is this
    one at its estimates; its standard errors are not its curvature."""
    spec = "weibull_ph_ri_laplace"
    want = REF[REF["spec"] == spec]
    val = {k: g["value"].astype(float).to_numpy() for k, g in want.groupby("stat")}
    fit, loglik = _fit(data, spec), _laplace(data)
    b = np.r_[val["b"][:4], np.log(val["b"][4])]
    assert loglik(b) == pytest.approx(val["ll"][0], rel=1e-14)
    top = maximise(loglik, b)
    np.testing.assert_allclose(_theta(fit), top, rtol=1e-10)
    assert np.abs(b - top).max() > 1e-6
    exact = np.sqrt(np.diag(np.linalg.inv(-hessian(loglik, top))))
    comp = fit.variance_components
    se = np.r_[
        fit.std_errors[["x1", "x2", "_cons", "ln_p"]],
        comp["se"].iloc[0] / comp["estimate"].iloc[0],
    ]
    np.testing.assert_allclose(se, exact, rtol=1e-9)
    stata = np.r_[val["se"][:4], val["se"][4] / val["b"][4]]
    assert np.abs(stata / exact - 1).max() > 0.01


@pytest.mark.parametrize("case", ["no_entry", "entry"])
def test_parfm_stops_short_of_the_maximum(case, data):
    ref = json.loads((FIX / "mestreg_parfm.json").read_text(encoding="utf-8"))[case]
    r = dict(zip(ref["term"], ref["estimate"]))
    b = np.r_[r["x1"], r["x2"], np.log([r["lambda"], r["rho"], r["sigma2"]])]
    loglik = _laplace(data, case == "entry")
    fit = sp.mestreg(
        "t ~ x1 + x2",
        data=data,
        event="e",
        group="g",
        start="t0" if case == "entry" else None,
        intmethod="laplace",
    )
    top = maximise(loglik, b)
    np.testing.assert_allclose(_theta(fit), top, rtol=1e-10)
    assert 1e-7 < np.abs(b - top).max() < 1e-5
    # the value parfm reports is 1e-5 away from the likelihood at its own
    # estimates: it locates the modes of the frailties to that accuracy
    assert 5e-6 < ref["ll"] - loglik(b) < 2e-5


def test_nested_rules_converge_to_the_same_integral(data):
    """At 7 points the two rules for the inner level differ by 3e-4 in a
    standard error; each is further than that (1e-3 and 8e-4) from its own
    15-point answer, and at 15 points they are the same (``test_stata``)."""
    name = {s.rsplit("_", 1)[1]: s for s in SPECS if "nested_mv" in s}
    few, many = (
        {t: (a, s) for t, a, _, s, _ in _pairs(_fit(data, name[k]), name[k])}
        for k in ("mv7", "mv15")
    )
    ours = max(abs(few[t][1] / many[t][1] - 1) for t in many)
    ref = {k: REF[(REF.spec == name[k]) & (REF.stat == "se")] for k in name}
    a, b = (ref[k]["value"].astype(float).to_numpy() for k in ("mv7", "mv15"))
    stata = np.abs(a / b - 1).max()
    assert 5e-4 < ours < 2e-3 and 5e-4 < stata < 2e-3


def test_laplace(data):
    """Same estimates to 5e-5; the standard errors here are the inverse
    curvature of the Laplace likelihood itself, checked by refitting at
    displaced values, while Stata's differ from it by up to 1.4%."""
    spec = "weibull_ph_ri_laplace"
    fit = _fit(data, spec)
    for term, est, b, _, se in _pairs(fit, spec):
        assert est == pytest.approx(b, rel=1e-4), term
    ll = float(REF[(REF["spec"] == spec) & (REF["stat"] == "ll")]["value"].iloc[0])
    # the maximum: not below the value Stata stopped at
    assert ll - 1e-10 <= fit.model_info["ll"] <= ll + 1e-7


@pytest.mark.parametrize("case", ["no_entry", "entry"])
def test_parfm(case, data):
    """Lognormal frailty by Laplace, with and without left truncation."""
    ref = json.loads((FIX / "mestreg_parfm.json").read_text(encoding="utf-8"))[case]
    want = dict(zip(ref["term"], ref["estimate"]))
    fit = sp.mestreg(
        "t ~ x1 + x2",
        data=data,
        event="e",
        group="g",
        start="t0" if case == "entry" else None,
        intmethod="laplace",
    )
    got = {
        "sigma2": fit.variance_components["estimate"].iloc[0],
        "rho": np.exp(fit.params["ln_p"]),
        "lambda": np.exp(fit.params["_cons"]),
        "x1": fit.params["x1"],
        "x2": fit.params["x2"],
    }
    # parfm maximises with a numerical gradient (observed 8e-6)
    for term, value in got.items():
        assert value == pytest.approx(want[term], rel=2e-5), term
    assert fit.model_info["ll"] == pytest.approx(ref["ll"], abs=2e-5)
