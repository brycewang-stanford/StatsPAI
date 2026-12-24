"""Configuration-level evidence for post-estimation and sensitivity analysis.

Pins what ``sp.validation_scope`` reports for ``test`` / ``lincom`` /
``nlcom`` / ``margins`` / ``contrast`` / ``sensemakr`` / ``evalue``
(``statspai/_validation_scope_post.py``). The first five are asked by name.
Their grid rows are checked against the committed Stata table: every fit and
command in it is covered, and a grid row claims no fit the table lacks.
"""

import itertools
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai import _validation_scope_post as post
from statspai.exceptions import MethodIncompatibility
from statspai.validation_scope import SCOPES

_FIX = pathlib.Path(__file__).parent / "reference_parity" / "_fixtures"
BY_NAME = ("test", "lincom", "nlcom", "margins", "contrast")

_VCE = {
    "ols": ("classical", "none"),
    "oim": ("classical", "none"),
    "robust": ("robust", "none"),
    "hc2": ("hc2", "none"),
    "hc3": ("hc3", "none"),
    "cluster": ("cluster", "none"),
    "twoway": ("twoway_per_term", "none"),
    "cr2": ("cr2", "none"),
    "expo": ("classical", "none"),
    "offset": ("classical", "none"),
    "aw": ("classical", "analytic"),
    "awrob": ("robust", "analytic"),
    "pw": ("robust", "sampling"),
    "pwcl": ("cluster", "sampling"),
    "fw": ("classical", "frequency"),
    "fwrob": ("robust", "frequency"),
}


def _fit_cell(name):
    est, spec, *rest = name.split("_")
    fit = {"reg": "ols", "xtfe": "panel_fe", "hdfe": "feols", "binomial": "glm_logit"}
    fit = fit.get(est, est)
    if est == "iv" and rest[0] == "large":
        fit = "iv_large"
    vce, weights = _VCE[spec]
    offset = {"expo": "exposure", "offset": "offset"}.get(spec, "none")
    return {"fit": fit, "vce": vce, "weights": weights, "offset": offset}


def _table():
    ref = pd.read_csv(_FIX / "scope_post_Stata.csv", skipinitialspace=True)
    return ref[["fit", "command", "term"]].drop_duplicates()


_MARGINS = {
    "dydx": {},
    "dydx90": {"level": "90"},
    "dydx_mem": {"method": "mem"},
    "dydx_at": {"at": "set"},
    "dydx_unc": {"variance": "unconditional"},
    "eyex": {"slope": "eyex"},
    "eydx": {"slope": "eydx"},
    "dyex": {"slope": "dyex"},
    "eyex_mem": {"slope": "eyex", "method": "mem"},
    "eydx_g": {"slope": "eydx"},
}
_CONTRAST = {
    "contrast_r": {},
    "contrast_r90": {"level": "90"},
    "contrast_ar": {"operator": "adjacent"},
    "contrast_gw": {"operator": "grand_mean"},
}
_MARGINS_BASE = dict(
    slope="dydx",
    method="ame",
    at="none",
    term="continuous",
    predict="default",
    variance="delta",
    subset="none",
    level="95",
)
_CONTRAST_BASE = dict(
    operator="reference",
    effect="difference",
    within="none",
    subset="none",
    level="95",
)


def _query(fit, command, term):
    """(function, cell) of one row of the Stata table."""
    cell = _fit_cell(fit)
    if command in _MARGINS:
        if re.match(r"\d+\.", term):
            kind = "factor"
        else:
            kind = "interacted" if fit.endswith("full") and term == "x1" else None
        return "margins", {
            **cell,
            **_MARGINS_BASE,
            **_MARGINS[command],
            "term": kind or "continuous",
        }
    if command in _CONTRAST:
        return "contrast", {**cell, **_CONTRAST_BASE, **_CONTRAST[command]}
    cell.pop("offset")
    if command.startswith("test"):
        joint = command in ("test_joint", "test_group")
        kind = "joint" if joint else "single"
        return "test", {**cell, "restriction": kind, "mtest": "none"}
    if command == "nlcom":
        return "nlcom", {**cell, "level": "95"}
    return "lincom", {**cell, "level": "90" if command.endswith("90") else "95"}


def test_every_fit_and_command_of_the_stata_table_is_covered():
    seen, checked = set(), 0
    for fit, command, term in _table().itertuples(index=False):
        if command == "dydx_default":  # the z convention, not claimed
            continue
        function, cell = _query(fit, command, term)
        key = (function, *sorted(cell.items()))
        if key in seen:
            continue
        seen.add(key)
        checked += 1
        scope = sp.validation_scope(function=function, **cell)
        unlike = function == "lincom" and cell["vce"] in ("twoway_per_term", "cr2")
        want = "estimate_only" if unlike else "covered"
        assert scope["status"] == want, (function, cell)
        if unlike:
            assert scope["outputs"]["interval"]["status"] == "disclosure"
    assert checked > 800


def test_grid_rows_claim_only_what_the_stata_table_has():
    have = set()
    for fit, command, term in _table().itertuples(index=False):
        if command != "dydx_default":
            function, cell = _query(fit, command, term)
            have.add((function, *sorted(cell.items())))
    for function in BY_NAME:
        for row in SCOPES[function].rows:
            if row.artifact != post.GRID or row.config["fit"] & {
                "fepois",
                "feglm_logit",
            }:  # those two are R's, pinned below
                continue
            # lincom's crit_dist= changes our side, not the Stata cell
            dims = sorted(set(row.config) - {"convention"})
            for values in itertools.product(*(sorted(row.config[d]) for d in dims)):
                cell = dict(zip(dims, values))
                assert (function, *sorted(cell.items())) in have, (function, cell)


NOT_COVERED = [
    # a variance or a fit no reference ran
    ("test", dict(fit="ols", vce="twoway", weights="none")),
    ("test", dict(fit="other", vce="classical", weights="none")),
    ("test", dict(fit="feols", vce="cluster", weights="analytic")),
    ("lincom", dict(fit="logit", vce="other", weights="none")),
    ("lincom", dict(fit="probit", vce="classical", weights="analytic")),
    ("nlcom", dict(fit="fepois", vce="cluster", weights="none")),
    ("margins", dict(fit="iv", vce="hc2")),
    ("margins", dict(fit="feglm_logit", vce="cluster")),
    ("margins", dict(fit="other", vce="classical")),
    # an option no reference ran after that fit
    ("margins", dict(fit="feols", vce="cluster", method="mem")),
    ("margins", dict(fit="ols", vce="hc3", variance="unconditional")),
    ("margins", dict(fit="probit", vce="classical", term="transformed")),
    ("margins", dict(fit="logit", vce="classical", predict="expression")),
    ("margins", dict(fit="ols", vce="classical", slope="eydx", method="mem")),
    ("margins", dict(fit="mlogit", vce="robust")),
    ("contrast", dict(fit="ols", vce="classical", within="interaction")),
    ("contrast", dict(fit="probit", vce="classical", effect="ratio")),
    ("contrast", dict(fit="feols", vce="classical")),
]


def _full(function, cell):
    base = {
        "test": dict(restriction="joint", mtest="none"),
        "lincom": dict(level="95"),
        "nlcom": dict(level="95"),
        "margins": dict(weights="none", offset="none", **_MARGINS_BASE),
        "contrast": dict(weights="none", offset="none", **_CONTRAST_BASE),
    }[function]
    return {**base, **cell}


@pytest.mark.parametrize("function,cell", NOT_COVERED)
def test_what_no_reference_ran_is_not_covered(function, cell):
    scope = sp.validation_scope(function=function, **_full(function, cell))
    assert scope["status"] == "not_covered"
    assert not scope["unchecked"]


def test_partial_cells_say_which_output_is_missing():
    # another level: the interval is not vouched for, the estimate is
    cell = dict(fit="ols", vce="classical", weights="none", level="other")
    scope = sp.validation_scope(function="lincom", **cell)
    assert scope["status"] == "estimate_only"
    assert scope["outputs"]["se"]["status"] == "reference"
    assert scope["outputs"]["interval"]["status"] == "not_covered"
    # absorbed Poisson: the SE differs from Stata's by a documented factor
    cell = _full("margins", dict(fit="fepois", vce="cluster"))
    scope = sp.validation_scope(function="margins", **cell)
    status = {k: v["status"] for k, v in scope["outputs"].items()}
    assert status == {
        "estimate": "reference",
        "se": "disclosure",
        "interval": "not_covered",
    }
    # LDV margins compare p-values and limits too
    cell = _full("margins", dict(fit="tobit", vce="classical", predict="ystar"))
    scope = sp.validation_scope(function="margins", **cell)
    assert scope["status"] == "covered"
    assert scope["outputs"]["interval"]["status"] == "reference"


def test_absorbed_glm_tests_and_combinations_are_the_r_rows():
    for fit in ("fepois", "feglm_logit"):
        for vce in ("classical", "cluster"):
            cell = dict(fit=fit, vce=vce, weights="none")
            for function in ("test", "lincom"):
                full = _full(function, cell)
                scope = sp.validation_scope(function=function, **full)
                assert scope["status"] == "covered"
    full = _full("test", dict(fit="fepois", vce="robust", weights="none"))
    assert sp.validation_scope(function="test", **full)["status"] == "not_covered"


def test_a_result_that_does_not_name_its_fit_is_refused():
    d = pd.read_csv(_FIX / "scope_post.csv")
    fit = sp.regress("yl ~ x1 + x2", d)
    for out in (sp.test(fit, "x1 x2"), sp.lincom(fit, "x1"), sp.margins(fit, d)):
        with pytest.raises(MethodIncompatibility):
            sp.validation_scope(out)
    # nothing is assumed about a dimension left out of the query
    scope = sp.validation_scope(function="margins", fit="ols", vce="classical")
    assert scope["status"] == "not_covered" and "weights" in scope["unchecked"]


@pytest.fixture(scope="module")
def sens():
    d = pd.read_csv(_FIX / "scope_post.csv")
    return d.assign(gf=d["g"].astype(str), dup=2 * d["x2"] + 1)


SENS = [
    (["x2", "h"], ["x2"], {}, ("numeric", "single", "one", "95"), "covered"),
    (["x2", "h"], None, {}, ("numeric", "single", "one", "95"), "covered"),
    (
        ["x2", "h"],
        ["x2"],
        {"alpha": 0.10, "kd": [1, 2]},
        ("numeric", "single", "multiple", "90"),
        "covered",
    ),
    (
        ["x2", "gf"],
        ["gf"],
        {"alpha": 0.10, "kd": [1, 2]},
        ("factor", "single", "multiple", "90"),
        "covered",
    ),
    (
        ["x2", "h"],
        ["x2"],
        {"kd": 1, "ky": 2, "alpha": 0.10},
        ("numeric", "single", "ky", "90"),
        "estimate_only",
    ),
    (
        ["x2", "dup"],
        {"both": ["x2", "dup"]},
        {},
        ("collinear", "group", "one", "95"),
        "estimate_only",
    ),
    (
        ["x2", "dup", "gf"],
        ["x2"],
        {},
        ("factor_collinear", "single", "one", "95"),
        "not_covered",
    ),
]


@pytest.mark.parametrize("controls,benchmark,kw,cell,status", SENS)
def test_sensemakr_is_read_from_the_result(sens, controls, benchmark, kw, cell, status):
    out = sp.sensemakr(
        sens, y="yl", treat="x1", controls=controls, benchmark=benchmark, **kw
    )
    scope = sp.validation_scope(out)
    names = ("controls", "benchmark", "strength", "level")
    assert scope["function"] == "sensemakr"
    assert scope["configuration"] == dict(zip(names, cell))
    assert scope["status"] == status
    if cell == ("numeric", "single", "ky", "90"):
        assert scope["outputs"]["diagnostic"]["status"] == "reference"
        assert scope["outputs"]["interval"]["status"] == "not_covered"


EVALUE = [
    (dict(estimate=2.5), ("rr", "na", "none", "null", "na")),
    (dict(estimate=2.5, se=0.2), ("rr", "na", "se", "null", "95")),
    (
        dict(estimate=2.5, ci=(1.5, 4), true=1.5, alpha=0.1),
        ("rr", "na", "ci", "set", "na"),
    ),
    (
        dict(estimate=2.0, se=0.2, measure="OR", rare=True, alpha=0.1),
        ("or", "true", "se", "null", "90"),
    ),
    (dict(estimate=2.0, measure="HR"), ("hr", "false", "none", "null", "na")),
    (dict(estimate=0.3, se=0.1, measure="SMD"), ("md", "na", "se", "null", "na")),
    (
        dict(estimate=0.3, ci=(0.1, 0.5), measure="MD"),
        ("md", "na", "ci", "null", "na"),
    ),
    (dict(estimate=0.1, se=0.02, measure="RD"), ("diff", "na", "se", "null", "95")),
]


@pytest.mark.parametrize("kw,cell", EVALUE)
def test_evalue_is_read_from_the_result(kw, cell):
    scope = sp.validation_scope(sp.evalue(**kw))
    names = ("measure", "rare", "limits", "true", "level")
    assert scope["function"] == "evalue"
    assert scope["configuration"] == dict(zip(names, cell))


@pytest.mark.parametrize(
    "kw,estimate,interval",
    [
        (dict(estimate=2.5, se=0.2, alpha=0.1), "reference", "reference"),
        (dict(estimate=2.5, se=0.2, alpha=0.2), "reference", "not_covered"),
        (dict(estimate=0.3, se=0.1, measure="MD"), "reference", "reference"),
        (dict(estimate=0.3, ci=(0.1, 0.5), measure="MD"), "reference", "not_covered"),
        (dict(estimate=0.1, se=0.02, measure="RD"), "not_covered", "not_covered"),
        (dict(estimate=2.0, measure="OR", rare=True, true=1.2), "not_covered", None),
    ],
)
def test_evalue_grades_the_estimate_and_the_limit_apart(kw, estimate, interval):
    scope = sp.validation_scope(sp.evalue(**kw))
    assert scope["outputs"]["estimate"]["status"] == estimate
    if interval is not None:
        assert scope["outputs"]["interval"]["status"] == interval


def test_the_recorded_keys_do_not_change_the_numbers(sens):
    out = sp.sensemakr(sens, y="yl", treat="x1", controls=["x2", "gf"])
    assert out["factor_controls"] == ["gf"] and out["omitted_columns"] == 0
    assert np.isfinite(out["rv_qa"])
    assert "alpha" not in sp.evalue(estimate=0.3, se=0.1, measure="MD")
