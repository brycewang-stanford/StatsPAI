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
