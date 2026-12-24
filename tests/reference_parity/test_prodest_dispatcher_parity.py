"""``sp.prod_fn`` and the aliases ``sp.opreg`` / ``sp.levpet`` / ``sp.acf``
against Stata and R ``prodest`` (Rovigatti and Mollisi).

References: ``_fixtures/prodest_Stata.json`` (``_generate_prodest_stata.do``,
Stata 18 MP, SSC ``prodest``, ``set type double``) and
``_fixtures/prodest_R.json`` (``_generate_prodest_R.R``, R ``prodest``
1.0.2), both on ``_fixtures/prodest_panel.csv`` (250 firms, unbalanced, 31
within-firm calendar gaps).

The claims are those of ``test_prodest_parity.py`` for the canonical names,
made here through the public dispatcher and the short aliases:

* the free-input coefficient of OP / LP is one OLS (stage 1): 1e-12 against
  both references;
* the state coefficient of OP / LP minimises a sum of squares at which both
  references stop an optimiser early (Stata Nelder-Mead from a random
  start at tolerance 1e-5, R BFGS). StatsPAI solves the first-order
  condition; its estimate is within 1e-5 of R's and 1e-2 of Stata's
  (observed 5.9e-6 and 4.3e-3 at most) and its criterion is no larger than
  at either reference estimate. This is why the grade is "aligned";
* ACF: StatsPAI returns an exact root of the just-identified moments, R
  stops within 1e-5 of the same root;
* ``prod_fn(method="wrdg", convention="prodest", vce="unadjusted")`` is
  Stata's stacked 2SLS: coefficients and variances at 1e-8.

Standard errors of OP / LP / ACF are bootstrap draws in both references and
are not compared.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.structural.production import op_lp_acf as _oplp

_FIX = Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "prodest_R.json").read_text(encoding="utf-8"))
ST = json.loads((_FIX / "prodest_Stata.json").read_text(encoding="utf-8"))

KW = dict(output="y", free="l", state="k", panel_id="id", time="year")
PROXY = {"op": "lninv", "lp": "m"}


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(_FIX / "prodest_panel.csv")


def _sse(panel, method, degree, theta):
    df = _oplp._prepare_panel(panel, "y", ["l"], ["k"], PROXY[method], "id", "year")
    stage = _oplp._OPLPStage2(df, "y", ["l"], ["k"], PROXY[method], degree, 3)
    return float(np.sum(stage.xi(np.array([theta]))[0] ** 2))


def _check_oplp(panel, r, method, degree):
    ref = ST[f"{method}_poly{degree}"]["b"]
    # stage 1 is one OLS on both sides
    np.testing.assert_allclose(r.coef["l"], ref["l"], rtol=1e-12)
    # stage 2: a minimiser. Stata's Newton-Raphson reaches it; the default
    # optimisers stop short
    newton = ST[f"{method}_poly{degree}_nr"]["b"]["k"]
    np.testing.assert_allclose(r.coef["k"], newton, rtol=1e-6)
    assert abs(r.coef["k"] - ref["k"]) / abs(r.coef["k"]) < 1e-2
    assert _sse(panel, method, degree, r.coef["k"]) <= _sse(
        panel, method, degree, ref["k"]
    )
    if degree == 2:  # R prodest hard-codes the degree-2 polynomial
        np.testing.assert_allclose(r.coef["l"], R[method]["pars"][0], rtol=1e-12)
        assert abs(r.coef["k"] - R[method]["pars"][1]) / abs(r.coef["k"]) < 1e-5
        assert _sse(panel, method, degree, r.coef["k"]) <= _sse(
            panel, method, degree, R[method]["pars"][1]
        )


@pytest.mark.parametrize("degree", [2, 3])
def test_opreg_matches_prodest(panel, degree):
    r = sp.opreg(
        panel, proxy="lninv", polynomial_degree=degree, drop_zero_proxy=False, **KW
    )
    _check_oplp(panel, r, "op", degree)


@pytest.mark.parametrize("degree", [2, 3])
def test_levpet_matches_prodest(panel, degree):
    r = sp.levpet(panel, proxy="m", polynomial_degree=degree, **KW)
    _check_oplp(panel, r, "lp", degree)


def test_acf_alias_lands_on_the_root_r_prodest_stops_next_to(panel):
    with pytest.warns(RuntimeWarning, match="distinct roots"):
        r = sp.acf(panel, proxy="m", polynomial_degree=2, **KW)
    beta = np.array([r.coef["l"], r.coef["k"]])
    newton = ST["acf_poly2_nr"]["b"]
    np.testing.assert_allclose(beta, [newton["l"], newton["k"]], rtol=1e-6)
    # R stops with criterion 9e-16, 5e-7 / 2.4e-6 from the exact root
    np.testing.assert_allclose(beta, R["acf"]["pars"], rtol=1e-5)


@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("method", ["op", "lp"])
def test_prod_fn_op_lp_match_prodest(panel, method, degree):
    extra = {"drop_zero_proxy": False} if method == "op" else {}
    r = sp.prod_fn(
        panel,
        proxy=PROXY[method],
        method=method,
        polynomial_degree=degree,
        **extra,
        **KW,
    )
    assert r.method == method
    _check_oplp(panel, r, method, degree)


def test_prod_fn_default_is_acf_and_matches_r_prodest(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # several roots, reported
        r = sp.prod_fn(panel, proxy="m", polynomial_degree=2, **KW)
    assert r.method == "acf"
    np.testing.assert_allclose([r.coef["l"], r.coef["k"]], R["acf"]["pars"], rtol=1e-5)
    newton = ST["acf_poly2_nr"]["b"]
    np.testing.assert_allclose(
        [r.coef["l"], r.coef["k"]], [newton["l"], newton["k"]], rtol=1e-6
    )


@pytest.mark.parametrize("degree", [2, 3])
def test_prod_fn_wrdg_prodest_convention_matches_stata(panel, degree):
    r = sp.prod_fn(
        panel,
        proxy="m",
        method="wrdg",
        polynomial_degree=degree,
        vce="unadjusted",
        convention="prodest",
        **KW,
    )
    ref = ST[f"wrdg_poly{degree}"]
    for c in ("l", "k"):
        # 1e-8: inside equation 1 the capital column duplicates the linear
        # term of the polynomial, so Stata's solve loses digits (observed 4e-9)
        np.testing.assert_allclose(r.coef[c], ref["b"][c], rtol=1e-8)
        np.testing.assert_allclose(r.std_errors[c] ** 2, ref["V_diag"][c], rtol=1e-8)
