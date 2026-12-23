"""Configuration-level evidence for the choice, count and system estimators.

Pins what ``sp.validation_scope`` reports for fits of ``ologit`` / ``oprobit``
/ ``mlogit`` / ``clogit`` / ``zip_model`` / ``zinb`` / ``hurdle`` /
``truncreg`` / ``betareg`` / ``biprobit`` / ``liml`` / ``sureg``
(``statspai/_validation_scope_ldv2.py``): which configurations a reference
ran, and that one no reference ran is not reported as covered.
"""

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "reference_parity" / "_fixtures"
EQ = {"s1": ("s1", ["x1", "z1"]), "s2": ("s2", ["x2", "z1"])}
REF, NONE = "reference", "not_covered"


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(_FIX / "ldv2_options_data.csv")


def _scope(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.validation_scope(fn(*a, **k))


def _liml(d, z=("z1", "z2", "z3"), **k):
    return _scope(
        sp.liml, data=d, y="yiv", x_endog=["endo"], x_exog=["x1"], z=list(z), **k
    )


def _clogit(d, y="choice", **k):
    return _scope(sp.clogit, f"{y} ~ x1 + x2", data=d, group="grp", **k)


def _trunc(d, **k):
    return _scope(sp.truncreg, d, "yt", ["x1", "x2"], **k)


def _beta(d, **k):
    return _scope(sp.betareg, d, "yf", ["x1", "x2"], **k)


def _hurdle(d, y="yzn", **k):
    return _scope(sp.hurdle, f"{y} ~ x1 + x2 | z1", d, **k)


# function, fit, recorded configuration, status of (estimate, se, interval)
CASES = [
    (
        "ologit",
        lambda d: _scope(sp.ologit, "yo ~ x1 + x2", d, vce="cluster gc"),
        {"vce": "cluster"},
        (REF, REF, REF),
    ),
    (
        "ologit",
        lambda d: _scope(sp.ologit, "yo ~ x1 + x2", d, robust="hc1"),
        {"vce": "hc1"},
        (REF, REF, NONE),
    ),
    (
        "oprobit",
        lambda d: _scope(sp.oprobit, "yo ~ x1 + x2", d, vce="robust"),
        {"vce": "robust"},
        (REF, REF, REF),
    ),
    (
        "mlogit",
        lambda d: _scope(sp.mlogit, "ym ~ x1 + x2", d, base_value=3),
        {"vce": "classical", "base": "other", "scale": "coefficient"},
        (REF, REF, REF),
    ),
    (
        "mlogit",
        lambda d: _scope(sp.mlogit, "ym ~ x1 + x2", d, rrr=True),
        {"base": "first", "scale": "rrr"},
        (REF, REF, REF),
    ),
    # relative-risk ratios were compared with the first category as the base
    (
        "mlogit",
        lambda d: _scope(sp.mlogit, "ym ~ x1 + x2", d, rrr=True, base_value=3),
        {"base": "other", "scale": "rrr"},
        (NONE, NONE, NONE),
    ),
    (
        "mlogit",
        lambda d: _scope(
            sp.mlogit, "ym ~ x1 + x2", d, base_value=3, constraints="[1]x1 = [2]x1"
        ),
        {"base": "other", "constraints": "set"},
        (NONE, NONE, NONE),
    ),
    (
        "clogit",
        lambda d: _clogit(d, vce="cluster gc"),
        {"layout": "long", "positives": "one", "dropped_groups": "none"},
        (REF, REF, REF),
    ),
    (
        "clogit",
        lambda d: _clogit(d, "yk"),
        {"positives": "several", "dropped_groups": "some"},
        (REF, REF, REF),
    ),
    (
        "clogit",
        lambda d: _clogit(d, alt="alt", case_vars=["inc"]),
        {"layout": "alternatives"},
        (REF, REF, REF),
    ),
    # the alternatives layout was compared on complete choice sets only
    (
        "clogit",
        lambda d: _clogit(
            d.assign(c=d["choice"] * (d["grp"] % 6 != 0)), "c", alt="alt"
        ),
        {"layout": "alternatives", "dropped_groups": "some"},
        (NONE, NONE, NONE),
    ),
    (
        "zip_model",
        lambda d: _scope(sp.zip_model, "yz ~ x1 + x2", d, inflate=["1"]),
        {"inflate": "constant"},
        (REF, REF, REF),
    ),
    (
        "zinb",
        lambda d: _scope(sp.zinb, "yzn ~ x1 + x2", d, inflate=["z1"], robust="hc0"),
        {"vce": "hc0", "inflate": "covariates", "dispersion": "interior"},
        (REF, REF, NONE),
    ),
    (
        "hurdle",
        lambda d: _hurdle(d, count_model="nb1"),
        {"count_model": "nb1", "dispersion": "interior"},
        (REF, REF, REF),
    ),
    # Stata counts the positives in the count part's factor: a documented
    # difference of the limits, not a comparison
    (
        "hurdle",
        lambda d: _hurdle(d, "yz", vce="robust"),
        {"vce": "robust", "count_model": "poisson"},
        (REF, REF, "disclosure"),
    ),
    (
        "truncreg",
        lambda d: _trunc(d, ll=0, ul=2.5, vce="robust"),
        {"vce": "robust", "truncation": "both"},
        (REF, REF, REF),
    ),
    (
        "truncreg",
        lambda d: _trunc(d, ll=None),
        {"truncation": "none"},
        (NONE, NONE, NONE),
    ),
    (
        "betareg",
        lambda d: _beta(d, z=["z1"], link="cloglog", vce="cluster gc"),
        {"link": "cloglog", "precision": "modelled", "information": "observed"},
        (REF, REF, REF),
    ),
    (
        "betareg",
        lambda d: _beta(d, z=["z1"], information="expected"),
        {"precision": "modelled", "information": "expected"},
        (REF, REF, NONE),
    ),
    # R was not run on this link and precision pair with expected information
    (
        "betareg",
        lambda d: _beta(d, z=["z1"], link="probit", information="expected"),
        {"link": "probit", "precision": "modelled", "information": "expected"},
        (REF, NONE, NONE),
    ),
    (
        "biprobit",
        lambda d: _scope(sp.biprobit, d, "b1", "b2", ["x1"], ["x2"], cluster="gc"),
        {"vce": "cluster"},
        (REF, REF, REF),
    ),
    (
        "liml",
        lambda d: _liml(d, robust="robust"),
        {"vce": "hc1", "small": "true", "identification": "over", "fuller": "none"},
        (REF, REF, REF),
    ),
    (
        "liml",
        lambda d: _liml(d, robust="robust", small=False),
        {"vce": "hc0", "small": "false"},
        (REF, REF, REF),
    ),
    (
        "liml",
        lambda d: _liml(d, robust="hc0"),
        {"vce": "hc0", "small": "true"},
        (REF, REF, NONE),
    ),
    # Fuller's correction on a just-identified equation
    (
        "liml",
        lambda d: _liml(d, z=["z1"], fuller=1),
        {"fuller": "set", "identification": "just"},
        (NONE, NONE, NONE),
    ),
    (
        "liml",
        lambda d: _liml(d, robust="many_weak"),
        {"vce": "many_weak"},
        (REF, "disclosure", NONE),
    ),
    (
        "sureg",
        lambda d: _scope(sp.sureg, EQ, d, method="iterative", small=True, dfk=True),
        {"method": "iterative", "small": "true", "dfk": "true"},
        (REF, REF, REF),
    ),
    (
        "sureg",
        lambda d: _scope(sp.sureg, EQ, d, constraints="[s1]z1 = [s2]z1"),
        {"method": "fgls", "constraints": "set"},
        (REF, REF, REF),
    ),
    (
        "sureg",
        lambda d: _scope(sp.sureg, EQ, d, method="ols"),
        {"method": "ols"},
        (REF, REF, NONE),
    ),
]
IDS = [f"{i}-{c[0]}" for i, c in enumerate(CASES)]


@pytest.mark.parametrize("function,make,config,outputs", CASES, ids=IDS)
def test_configuration_and_outputs(d, function, make, config, outputs):
    scope = make(d)
    assert scope["function"] == function
    assert None not in scope["configuration"].values()
    assert config.items() <= scope["configuration"].items()
    for name, status in zip(("estimate", "se", "interval"), outputs):
        assert scope["outputs"].get(name, {"status": NONE})["status"] == status, name
    summary = {REF: {REF: "covered"}.get(outputs[1], "estimate_only")}
    assert scope["status"] == summary.get(outputs[0], "not_covered")


def test_a_dispersion_at_the_boundary_is_not_covered():
    """No overdispersion in the data: the fit is the Poisson limit."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    y = rng.binomial(4, 1 / (1 + np.exp(-0.3 * x)))
    d = pd.DataFrame({"y": y * (rng.random(600) > 0.3), "x": x})
    for fn, kw in ((sp.zinb, {"inflate": ["1"]}), (sp.hurdle, {"count_model": "nb"})):
        scope = _scope(fn, "y ~ x", d, **kw)
        assert scope["configuration"]["dispersion"] == "boundary"
        assert scope["status"] == "not_covered"


def test_the_configurations_the_map_leaves_out_by_name():
    for function, config in (
        ("zinb", dict(vce="robust", inflate="constant", dispersion="boundary")),
        (
            "sureg",
            dict(method="ols", dfk="true", small="false", constraints="none"),
        ),
        (
            "clogit",
            dict(
                vce="classical",
                layout="alternatives",
                positives="several",
                dropped_groups="none",
            ),
        ),
    ):
        scope = sp.validation_scope(function=function, **config)
        assert scope["status"] == "not_covered", function
