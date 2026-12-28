"""``sp.panel(method='chamberlain')`` against Stata 18 and R plm 2.6.7.

Chamberlain's (1982) projection of the unit effect on the regressors of every
period, on ``_fixtures/chamberlain_data.csv`` (150 units, 5 periods, shuffled
rows, errors heteroskedastic and serially correlated, period effects, a state
shock).

* ``cre_estimator='gls'``: ``xtreg, re`` and ``plm(model='random')`` with the
  regressors of every period added by hand.
* ``cre_estimator='minimum_distance'``: ``plm::piest`` (coefficients, Pi,
  standard errors and test); in Stata the restricted ``gmm`` with the inverse
  variance of the reduced form as weight (same coefficients; its standard
  errors and J with ``ssc='stata'``).
  SSC ``randcoef`` is not a reference: its CRE weight sets the covariances
  between the T equations to zero.

Generators: ``_generate_chamberlain.R`` (also writes the data) and ``.do``.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "chamberlain_R.json").read_text(encoding="utf-8"))
_S = pd.read_csv(_FIX / "chamberlain_Stata.csv")
_S["term"] = _S["term"].str.strip()
STATA = {k: g.set_index("term") for k, g in _S.groupby("case")}
HOW = dict(entity="id", time="t", method="chamberlain")
MD = dict(HOW, cre_estimator="minimum_distance")
TOL = 1e-6


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(_FIX / "chamberlain_data.csv")


def _r_name(term):
    """plm's ``x1.2003`` / ``x1_t2003`` -> ``_lambda_x1_t2003``."""
    if term == "(Intercept)":
        return "Intercept"
    var, _, period = term.replace("_t", ".").partition(".")
    return f"_lambda_{var}_t{period}" if period else var


def _stata_name(term):
    if term == "_cons":
        return "Intercept"
    if term.startswith("l:"):  # gmm: l:x12003 is x1 in 2003, l:z is z
        term = term[2:]
        return "z" if term == "z" else f"_lambda_{term[:-4]}_t{term[-4:]}"
    term = term.removesuffix(":_cons")
    if term.endswith(".t"):
        return f"C(t)[T.{term[:4]}]"
    return f"_lambda_{term}" if "_t2" in term else term


def _table(case):
    """The coefficient rows of a Stata case, under our names."""
    ref = STATA[case]
    rows = ref[ref["se"].notna()]
    rows = rows[~rows.index.str.match(r"^a\d{4}")]
    return rows.rename(index=_stata_name)


# --------------------------------------------------------------------------
# GLS
# --------------------------------------------------------------------------
VCE = {
    "gls_unadjusted": {},
    "gls_robust": {"robust": "robust"},
    "gls_cluster_st": {"cluster": "st"},
}


@pytest.mark.parametrize("case", list(VCE))
def test_gls_matches_xtreg(d, case):
    fit = sp.panel(d, "y ~ x1 + x2 + h + z", cre_estimator="gls", **HOW, **VCE[case])
    ref = _table(case)
    assert set(ref.index) == set(fit.params.index)
    np.testing.assert_allclose(fit.params[ref.index], ref["b"], rtol=TOL)
    np.testing.assert_allclose(fit.std_errors[ref.index], ref["se"], rtol=TOL)
    np.testing.assert_allclose(fit.pvalues[ref.index], ref["p"], rtol=TOL)
    ci = fit.conf_int().loc[ref.index].to_numpy()
    np.testing.assert_allclose(ci, ref[["ll", "ul"]], rtol=TOL)
    scalar = STATA[case]["b"]
    for ours, theirs in (("within", "r2_w"), ("between", "r2_b"), ("overall", "r2_o")):
        assert fit.diagnostics[f"R-squared ({ours})"] == pytest.approx(
            scalar[theirs], rel=TOL
        )
    # Stata's test of the 15 added columns
    assert fit.diagnostics["CRE Wald df"] == scalar["wald_df"] == 15
    assert fit.diagnostics["CRE Wald chi2"] == pytest.approx(scalar["wald"], rel=TOL)


def test_gls_with_period_dummies_matches_xtreg(d):
    fit = sp.panel(d, "y ~ x1 + x2 + h + C(t)", robust="robust", **HOW)
    ref = _table("gls_time_robust")
    assert set(ref.index) == set(fit.params.index)
    np.testing.assert_allclose(fit.params[ref.index], ref["b"], rtol=TOL)
    np.testing.assert_allclose(fit.std_errors[ref.index], ref["se"], rtol=TOL)


def test_gls_balance_keeps_the_complete_units(d):
    """12 missing values: the units with one leave, as in Stata by hand."""
    fit = sp.panel(d, "y ~ x1 + x2m", robust="robust", balance=True, **HOW)
    ref = _table("gls_complete_robust").rename(index=lambda s: s)
    assert fit.diagnostics["N entities"] == R["n_complete"] == 138
    np.testing.assert_allclose(fit.params[ref.index], ref["b"], rtol=TOL)
    np.testing.assert_allclose(fit.std_errors[ref.index], ref["se"], rtol=TOL)


def test_gls_matches_plm_random(d):
    fit = sp.panel(d, "y ~ x1 + x2 + h + z", cre_estimator="gls", **HOW)
    cr0 = sp.panel(d, "y ~ x1 + x2 + h + z", cluster="entity", ssc="none", **HOW)
    for got, ref in ((fit, R["gls"]), (cr0, R["gls_cr0"])):
        names = [_r_name(k) for k in ref["b"]]
        assert set(names) == set(got.params.index)
        np.testing.assert_allclose(got.params[names], [*ref["b"].values()], rtol=TOL)
        np.testing.assert_allclose(
            got.std_errors[names], [*ref["se"].values()], rtol=TOL
        )
    names = [_r_name(k) for k in R["gls"]["p"]]
    np.testing.assert_allclose(fit.pvalues[names], [*R["gls"]["p"].values()], rtol=TOL)


def test_gls_slopes_are_the_within_estimates(d):
    """Chamberlain (1982), Mundlak (1978): with the projection in the model
    GLS gives the fixed-effects slopes; plm's within fit is the reference."""
    fit = sp.panel(d, "y ~ x1 + x2 + h + z", **HOW)
    ref = R["within"]["b"]
    np.testing.assert_allclose(fit.params[[*ref]], [*ref.values()], rtol=1e-10)
    # also with period effects, where the regressors are two-way demeaned
    dummies = sp.panel(d, "y ~ x1 + x2 + C(t)", **HOW)
    twoway = sp.panel(d, "y ~ x1 + x2", entity="id", time="t", method="twoway")
    np.testing.assert_allclose(
        dummies.params[["x1", "x2"]], twoway.params[["x1", "x2"]], rtol=1e-10
    )


# --------------------------------------------------------------------------
# Minimum distance
# --------------------------------------------------------------------------
_MD_R = {
    "md": "y ~ x1 + x2 + h",
    "md_one": "y ~ x1",
    "md_complete": "y ~ x1 + x2m",
}


@pytest.mark.parametrize("robust", ["robust", "nonrobust"])
@pytest.mark.parametrize("model", list(_MD_R))
def test_minimum_distance_matches_piest(d, model, robust):
    ref = R[f"{model}_{robust}"]
    how = dict(MD, robust=robust, balance=model == "md_complete")
    fit = sp.panel(d, _MD_R[model], **how)
    names = [_r_name(k) for k in ref["b"]]
    assert set(names) == set(fit.params.index)
    np.testing.assert_allclose(fit.params[names], [*ref["b"].values()], rtol=TOL)
    np.testing.assert_allclose(fit.std_errors[names], [*ref["se"].values()], rtol=TOL)
    np.testing.assert_allclose(fit.pvalues[names], [*ref["p"].values()], rtol=TOL)
    # Pi, one row for each period's regression (plm: regressor within period)
    lambdas = [n for n in names if n.startswith("_lambda_")]
    pi = fit.data_info["pi"][lambdas].to_numpy()
    np.testing.assert_allclose(pi.ravel(), ref["pi"], rtol=TOL)
    assert fit.diagnostics["Minimum distance df"] == ref["df"]
    assert fit.diagnostics["Minimum distance chi2"] == pytest.approx(
        ref["chi2"], rel=TOL
    )
    assert fit.diagnostics["Minimum distance p-value"] == pytest.approx(
        ref["pvalue"], rel=TOL
    )
    # by name, and the variance of the weight: the same coefficients
    named = sp.panel(d, _MD_R[model], ssc="none", **how)
    np.testing.assert_array_equal(named.std_errors, fit.std_errors)
    assert fit.model_info["ssc"] == "none"
    gmm = sp.panel(d, _MD_R[model], ssc="stata", **how)
    np.testing.assert_allclose(gmm.params[names], [*ref["b"].values()], rtol=TOL)


@pytest.mark.parametrize("robust", ["robust", "nonrobust"])
@pytest.mark.parametrize("z", ["", " + z"])
def test_minimum_distance_matches_stata_gmm(d, robust, z):
    case = ("md_z_" if z else "md_") + robust
    fit = sp.panel(d, f"y ~ x1 + x2 + h{z}", robust=robust, ssc="stata", **MD)
    ref = _table(case)
    assert set(ref.index) == set(fit.params.index)
    np.testing.assert_allclose(fit.params[ref.index], ref["b"], rtol=TOL)
    np.testing.assert_allclose(fit.std_errors[ref.index], ref["se"], rtol=TOL)
    scalar = STATA[case]["b"]
    assert fit.diagnostics["Minimum distance df"] == scalar["J_df"]
    assert fit.diagnostics["Minimum distance chi2"] == pytest.approx(
        scalar["J"], rel=TOL
    )
    # the period intercepts are gmm's equation constants
    for year, value in fit.model_info["period_intercepts"].items():
        assert value == pytest.approx(scalar[f"a{year}:_cons"], rel=TOL)


def test_cluster_on_the_unit_is_the_robust_weight(d):
    a = sp.panel(d, "y ~ x1 + x2", robust="robust", **MD)
    b = sp.panel(d, "y ~ x1 + x2", cluster="entity", **MD)
    np.testing.assert_allclose(b.params, a.params, rtol=1e-14)
    np.testing.assert_allclose(b.std_errors, a.std_errors, rtol=1e-14)


def test_unbalanced_panel_is_refused_as_in_plm(d):
    assert R["unbalanced"] == "'piest' not implemented for unbalanced data"
    for how in (HOW, MD):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="balanced"):
            sp.panel(d.iloc[1:], "y ~ x1", **how)
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="12 of 150"):
            sp.panel(d, "y ~ x1 + x2m", **how)
