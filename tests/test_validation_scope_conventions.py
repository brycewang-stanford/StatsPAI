"""The ``convention`` dimension: a fit records the switch it ran under.

Every default configuration keeps the grade it had; the setting that returns
a reference's own number is a covered cell of its own.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.validation_scope import SCOPES


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 400
    d = pd.DataFrame(rng.normal(size=(n, 4)), columns=["x1", "x2", "z1", "z2"])
    d["g"], d["h"] = np.arange(n) % 20, np.arange(n) % 17
    d["w"] = 1.0 + np.arange(n) % 4
    d["e"] = d.z1 + d.z2 + rng.normal(size=n)
    d["y"] = 1 + d.x1 + d.e + rng.normal(size=n)
    d["b"] = (d.x1 + rng.normal(size=n) > 0).astype(int)
    d["c"] = rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 0.3 * d.x1)))
    return d


D = _data()
IV = "y ~ x1 + (e ~ z1 + z2)"
FITS = {
    "stata_jackknife": (
        lambda **k: sp.regress("y ~ x1", D, vce="jackknife", cluster="g", **k),
        {"convention": "stata"},
        "stata",
    ),
    "clubsandwich": (
        lambda **k: sp.regress("y ~ x1", D, vce="cr2", cluster="g", weights="w", **k),
        {"convention": "clubsandwich"},
        "clubsandwich",
    ),
    "per_term": (
        lambda **k: sp.regress("y ~ x1", D, cluster=["g", "h"], **k),
        {"cluster_df": "per_term"},
        "per_term",
    ),
    "iv": (
        lambda **k: sp.iv(IV, D, cluster=["g", "h"], **k),
        {"psd_correct": False},
        "raw_twoway",
    ),
    "probit": (
        lambda **k: sp.probit("b ~ x1", data=D, robust="hc1", **k),
        {"information": "expected"},
        "expected",
    ),
    "nbreg": (
        lambda **k: sp.nbreg("c ~ x1", data=D, **k),
        {"information": "expected"},
        "expected",
    ),
    "hurdle": (
        lambda **k: sp.hurdle("c ~ x1", data=D, robust="robust", **k),
        {"ssc": "stata"},
        "stata",
    ),
}


@pytest.mark.parametrize("name", list(FITS))
def test_the_switch_is_a_covered_cell(name):
    fit, switch, value = FITS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = sp.validation_scope(fit())
        switched = sp.validation_scope(fit(**switch))
    assert default["configuration"]["convention"] == "default"
    assert switched["configuration"]["convention"] == value
    assert switched["status"] == "covered"
    kinds = {e["kind"] for e in switched["outputs"]["se"]["evidence"]}
    assert kinds == {"T2"}


def test_ivreg_is_graded_by_the_matrix_it_reports():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = sp.validation_scope(sp.ivreg(IV, D, cluster=["g", "h"]))
        fit = sp.ivreg(IV, D, cluster=["g", "h"], psd_correct=False)
        scope = sp.validation_scope(fit)
    assert default["configuration"]["convention"] == "default"
    assert scope["configuration"]["convention"] == "raw_twoway"
    assert scope["status"] == "covered"
    assert SCOPES["ivreg"] is SCOPES["iv"]


def test_a_query_by_name_assumes_the_default():
    scope = sp.validation_scope(function="ddd", method="dr", vce="analytic")
    assert scope["configuration"]["convention"] == "default"
    cell = dict(covariates="set", weights="none", crit_dist="normal")
    query = dict(function="ddd", method="dr", vce="analytic", **cell)
    assert sp.validation_scope(**query)["status"] == "estimate_only"
    assert sp.validation_scope(convention="n-1", **query)["status"] == "covered"


def test_the_switch_covers_no_neighbouring_cell():
    """An unweighted CR2 under clubSandwich's spelling was not compared."""
    scope = sp.validation_scope(
        function="regress", vce="cr2", weights="none", convention="clubsandwich"
    )
    assert scope["outputs"]["se"]["status"] == "not_covered"
