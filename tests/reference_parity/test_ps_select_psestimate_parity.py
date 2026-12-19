"""``sp.ps_select`` against Stata ``psestimate`` (SSC, Alvaro Carril), T2.

``psestimate`` 1.5.3 implements the stepwise propensity-score specification
of Imbens and Rubin (2015, ch. 13): linear terms enter while the largest
likelihood-ratio statistic exceeds ``clinear``, then squares and products
of the selected covariates while it exceeds ``cquadratic``. Both sides read
``_fixtures/ps_select_data.csv`` (the bundled NSW / PSID-1 sample, written
by ``_generate_ps_select_data.py``); ``_generate_ps_select_Stata.do`` wrote
``ps_select_Stata.json`` with Stata 18.

Four configurations: four basic covariates with the default thresholds, no
basic covariate, raised thresholds (2 and 4), and the linear stage alone.
Compared in each:

* the selected terms **in order of entry** (the whole search path);
* the log-likelihood, coefficients and standard errors of the final logit.

Tolerances. ``psestimate`` has no tolerance option and fits with Stata's
default stopping rule; with earnings in dollars that leaves one of the four
final fits about 6e-6 short in the coefficients (its log-likelihood is
2.4e-11 below ours). The fixture therefore also holds the same final
specification refitted by Stata with ``tolerance(1e-13) ltolerance(0)
nrtolerance(1e-13)`` (``*_tight``): against that fit coefficients and
standard errors agree to 1e-9 (observed 4e-11). Against psestimate's own
stored fit the bound is 1e-5, which is the size of Stata's stopping rule
and nothing else, as the tight fit shows.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "ps_select_Stata.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "ps_select_data.csv")
DEMO = ["age", "educ", "black", "hispanic", "married", "nodegree"]
CASES = {
    "basic4": dict(basic=["re74", "re75", "u74", "u75"], candidates=DEMO),
    "nobasic": dict(candidates=DEMO + ["re74", "re75", "u74", "u75"]),
    "thresholds": dict(
        basic=["re75"], candidates=DEMO + ["re74"], c_lin=2.0, c_qua=4.0
    ),
    "noquad": dict(
        basic=["re74", "re75"], candidates=DEMO + ["u74", "u75"], quadratic=False
    ),
}


def _stata_name(name: str) -> str:
    """``c.a#c.b`` -> ``a_x_b`` (sorted), ``c.a#c.a`` -> ``a_sq``."""
    if name == "_cons":
        return "Intercept"
    if "#" not in name:
        return name
    a, b = (part[2:] for part in name.split("#"))
    return f"{a}_sq" if a == b else "_x_".join(sorted((a, b)))


def _our_name(name: str) -> str:
    return "_x_".join(sorted(name.split("_x_"))) if "_x_" in name else name


@pytest.fixture(scope="module")
def fits():
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, kwargs in CASES.items():
            out[key] = sp.ps_select(DATA, "treat", **kwargs)
    return out


@pytest.mark.parametrize("key", sorted(CASES))
def test_selected_terms_and_their_order_equal_psestimate(fits, key):
    sel = fits[key]
    want = [_stata_name(n) for n in REF[key]["colnames"].split()][:-1]
    got = [_our_name(n) for n in sel.linear_terms + sel.quadratic_terms]
    assert got == want
    assert int(REF[key]["N"]) == len(DATA)


def _coef(sel, ref):
    params, ses = sel.model.params, sel.model.std_errors
    by_name = {_our_name(n): n for n in params.index}
    order = [by_name[_stata_name(n)] for n in ref["colnames"].split()]
    return params[order].to_numpy(), ses[order].to_numpy()


@pytest.mark.parametrize("key", sorted(CASES))
def test_final_logit_equals_stata_at_a_tight_stopping_rule(fits, key):
    ref = REF[key + "_tight"]
    b, se = _coef(fits[key], ref)
    # the log-likelihood is flat at the optimum: 1e-12 relative
    assert fits[key].loglik == pytest.approx(ref["ll"], rel=1e-12)
    np.testing.assert_allclose(b, ref["b"], rtol=1e-9)
    np.testing.assert_allclose(se, ref["se"], rtol=1e-9)


@pytest.mark.parametrize("key", sorted(CASES))
def test_final_logit_equals_psestimates_stored_fit(fits, key):
    ref = REF[key]
    b, se = _coef(fits[key], ref)
    assert fits[key].loglik == pytest.approx(ref["ll"], rel=1e-9)
    # 1e-5: Stata's default stopping rule (see the module docstring)
    np.testing.assert_allclose(b, ref["b"], rtol=1e-5)
    np.testing.assert_allclose(se, ref["se"], rtol=1e-5)


def test_the_second_order_stage_is_exercised():
    """Guards the fixture: products and a square enter in one case."""
    names = REF["basic4"]["colnames"].split()
    assert "c.educ#c.educ" in names and "c.u74#c.re75" in names
    assert "#" not in REF["noquad"]["colnames"]
