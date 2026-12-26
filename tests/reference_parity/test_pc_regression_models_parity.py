"""Regression tools against Stata 18 and R 4.5.2 on the same bytes.

``sp.hetprobit``, ``sp.hetregress``, ``sp.rreg``, ``sp.tpoisson``,
``sp.tnbreg``, ``sp.mle``, ``sp.fracpoly``, ``sp.cfregress``, ``sp.anova``,
``sp.rolling``, ``sp.dispersiontest``, ``sp.check_zeroinflation``,
``sp.invlogit``, ``sp.ivqreg`` and ``sp.snaft``, each against the
implementation its docstring names. Frozen references:

* ``_fixtures/pc_regression_Stata.csv`` from
  ``_generate_pc_regression_Stata.do`` (official Stata 18 commands);
* ``_fixtures/pc_regression_ivqr_Stata.csv`` from
  ``_generate_pc_regression_ivqr_Stata.do`` (``ivqregress iqr``);
* ``_fixtures/pc_regression_R.json`` from ``_generate_pc_regression_R.R``
  (AER, performance, MASS, car, stats).

Data: ``_fixtures/pc_regression_*.csv`` (``_generate_pc_regression_data.py``),
``dynamic_modelling.csv`` and ``rd_iv_ivqr.csv``.

Tolerances
----------
* ``CLOSED`` = 1e-10 relative for closed-form quantities (least squares,
  sums of squares, one linear solve). Observed gaps are 1e-15 to 1e-13.
* ``ML`` = 1e-7 relative for maximum-likelihood coefficients and standard
  errors. Stata was run with ``tolerance(1e-12) ltolerance(1e-14)
  nrtolerance(1e-12)``; what is left is where our optimiser stops (observed:
  1e-15 to 2e-7 in the coefficients, up to 5e-8 in the standard errors).
  Exceptions are stated at the test.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
CLOSED = 1e-10
ML = 1e-7


def _data(name: str) -> pd.DataFrame:
    return pd.read_csv(FIX / f"pc_regression_{name}.csv", float_precision="round_trip")


def _keyed(name: str) -> dict:
    table = pd.read_csv(
        FIX / name, skipinitialspace=True, na_values=".", float_precision="round_trip"
    )
    return dict(zip(table["key"], table["value"]))


@pytest.fixture(scope="module")
def S():
    return _keyed("pc_regression_Stata.csv")


@pytest.fixture(scope="module")
def R():
    return json.loads((FIX / "pc_regression_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ldv():
    return _data("ldv")


def _bse(S, key):
    """e(b) and the square roots of the diagonal of e(V), in Stata's order."""
    b, se, j = [], [], 1
    while f"{key}.b.{j}" in S:
        b.append(S[f"{key}.b.{j}"])
        se.append(S[f"{key}.se.{j}"])
        j += 1
    return np.array(b), np.array(se)


def _series(S, key):
    out, i = [], 1
    while f"{key}.{i}" in S:
        out.append(S[f"{key}.{i}"])
        i += 1
    return np.array(out)


def _mat(S, key, rows, cols):
    return np.array(
        [[S[f"{key}.{i}.{j}"] for j in range(1, cols + 1)] for i in range(1, rows + 1)]
    )


def _same_fit(fit, S, key, names, rtol=ML, se_rtol=None, atol=0.0):
    """Coefficients and standard errors, ``names`` in Stata's order."""
    b, se = _bse(S, key)
    assert len(b) == len(names) == len(fit.params)
    np.testing.assert_allclose(
        fit.params[names].to_numpy(), b, rtol=rtol, atol=atol, err_msg=key
    )
    np.testing.assert_allclose(
        fit.std_errors[names].to_numpy(), se, rtol=se_rtol or rtol, err_msg=key
    )


# --------------------------------------------------------------- hetprobit
HP = ["x1", "x2", "Intercept", "lnsigma:z"]


@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("oim", {}),
        ("robust", {"vce": "robust"}),
        ("cluster", {"cluster": "g"}),
    ],
)
def test_hetprobit_matches_stata(S, ldv, key, kwargs):
    # hetprobit yb x1 x2, het(z) [vce(robust) | vce(cluster g)]
    fit = sp.hetprobit(ldv, y="yb", x=["x1", "x2"], het=["z"], **kwargs)
    _same_fit(fit, S, f"hetprobit.{key}", HP)


def test_hetprobit_likelihood_and_lr_test_match_stata(S, ldv):
    fit = sp.hetprobit(ldv, y="yb", x=["x1", "x2"], het=["z"])
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        S["hetprobit.oim.ll"], rel=1e-12
    )
    # e(chi2_c), e(p_c): LR test of lnsigma = 0. The statistic is twice a
    # difference of two log-likelihoods near -232, so 1e-12 in either is
    # 1e-9 of a statistic of 0.18.
    test = fit.model_info["het_test"]
    assert test["chi2"] == pytest.approx(S["hetprobit.oim.chi2_c"], rel=1e-8)
    assert test["p_value"] == pytest.approx(S["hetprobit.oim.p_c"], rel=1e-8)
    # two variables in the variance equation
    two = sp.hetprobit(ldv, y="yb", x=["x1"], het=["z", "x2"])
    _same_fit(
        two, S, "hetprobit.two_het", ["x1", "Intercept", "lnsigma:z", "lnsigma:x2"]
    )
    assert two.diagnostics["log_likelihood"] == pytest.approx(
        S["hetprobit.two_het.ll"], rel=1e-12
    )


# -------------------------------------------------------------- hetregress
HR = ["x1", "x2", "Intercept", "lnsigma2:z", "lnsigma2:Intercept"]


@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("ml", {}),
        ("robust", {"vce": "robust"}),
        ("cluster", {"cluster": "g"}),
    ],
)
def test_hetregress_ml_matches_stata(S, ldv, key, kwargs):
    # hetregress y x1 x2, het(z) [vce(robust) | vce(cluster g)]
    fit = sp.hetregress(ldv, y="y", x=["x1", "x2"], het=["z"], **kwargs)
    _same_fit(fit, S, f"hetregress.{key}", HR)


def test_hetregress_tests_and_two_step_match_stata(S, ldv):
    ml = sp.hetregress(ldv, y="y", x=["x1", "x2"], het=["z"])
    assert ml.diagnostics["log_likelihood"] == pytest.approx(
        S["hetregress.ml.ll"], rel=1e-12
    )
    # LR test of homoskedasticity, e(chi2_c) / e(p_c)
    assert ml.model_info["het_test"]["chi2"] == pytest.approx(
        S["hetregress.ml.chi2_c"], rel=1e-9
    )
    assert ml.model_info["het_test"]["p_value"] == pytest.approx(
        S["hetregress.ml.p_c"], rel=1e-8
    )
    # hetregress ..., twostep: Harvey's estimator is closed form, and its
    # test of homoskedasticity is a Wald test
    two = sp.hetregress(ldv, y="y", x=["x1", "x2"], het=["z"], method="twostep")
    _same_fit(two, S, "hetregress.twostep", HR, rtol=CLOSED)
    assert two.model_info["het_test"]["type"] == "Wald"
    assert two.model_info["het_test"]["chi2"] == pytest.approx(
        S["hetregress.twostep.chi2_c"], rel=CLOSED
    )
    assert two.model_info["het_test"]["p_value"] == pytest.approx(
        S["hetregress.twostep.p_c"], rel=CLOSED
    )
    # two variables in the variance equation, both estimators
    names = ["x1", "Intercept", "lnsigma2:z", "lnsigma2:x2", "lnsigma2:Intercept"]
    _same_fit(
        sp.hetregress(ldv, y="y", x=["x1"], het=["z", "x2"], method="twostep"),
        S,
        "hetregress.twostep2",
        names,
        rtol=CLOSED,
    )
    _same_fit(
        sp.hetregress(ldv, y="y", x=["x1"], het=["z", "x2"]),
        S,
        "hetregress.ml2",
        names,
    )


# -------------------------------------------------------------------- rreg
def test_rreg_matches_stata(S, ldv):
    # rreg y x1 x2, genwt(w): the iterations are a fixed sequence of
    # weighted least-squares fits with the same stopping rule, so the
    # answer is the same to rounding (observed 4e-16)
    fit = sp.rreg(ldv, y="y", x=["x1", "x2"])
    _same_fit(fit, S, "rreg.default", ["x1", "x2", "Intercept"], rtol=CLOSED)
    w = np.asarray(fit.data_info["weights"], dtype=float)
    np.testing.assert_allclose(w, _series(S, "rreg.default.w"), atol=1e-12)
    assert w.sum() == pytest.approx(S["rreg.default.sum_w"], rel=CLOSED)
    assert fit.diagnostics["rmse"] == pytest.approx(S["rreg.default.rmse"], rel=CLOSED)


def test_rreg_options_match_stata(S, ldv):
    # rreg ..., tune(5): Stata's tuning constant t is the biweight constant
    # 4.685 * t / 7
    tuned = sp.rreg(ldv, y="y", x=["x1", "x2"], biweight_c=4.685 * 5 / 7)
    _same_fit(tuned, S, "rreg.tune5", ["x1", "x2", "Intercept"], rtol=CLOSED)
    assert np.asarray(tuned.data_info["weights"]).sum() == pytest.approx(
        S["rreg.tune5.sum_w"], rel=CLOSED
    )
    # rreg y x1 x2 z, tolerance(1e-6)
    tight = sp.rreg(ldv, y="y", x=["x1", "x2", "z"], tol=1e-6)
    _same_fit(tight, S, "rreg.tol", ["x1", "x2", "z", "Intercept"], rtol=CLOSED)
    assert np.asarray(tight.data_info["weights"]).sum() == pytest.approx(
        S["rreg.tol.sum_w"], rel=CLOSED
    )


# ---------------------------------------------------------------- tpoisson
TP = ["x1", "x2", "Intercept"]


@pytest.mark.parametrize(
    "key, query, kwargs",
    [
        ("ll0", "cnt > 0", {}),
        ("ll0_robust", "cnt > 0", {"vce": "robust"}),
        ("ll0_cluster", "cnt > 0", {"cluster": "g"}),
        ("ll0_ul6", "cnt > 0 and cnt < 6", {"ul": 6}),
        ("ll1", "cnt > 1", {"ll": 1}),
        # observed 1.2e-7 in the coefficients: 2e-7 for this one
        ("ul5", "cnt < 5", {"ll": None, "ul": 5}),
    ],
)
def test_tpoisson_matches_stata(S, ldv, key, query, kwargs):
    # tpoisson cnt x1 x2 if <query>, ll() ul() [vce()]
    fit = sp.tpoisson(ldv.query(query), y="cnt", x=["x1", "x2"], **kwargs)
    _same_fit(fit, S, f"tpoisson.{key}", TP, rtol=2e-7 if key == "ul5" else ML)
    if f"tpoisson.{key}.ll" in S:
        assert fit.diagnostics["log_likelihood"] == pytest.approx(
            S[f"tpoisson.{key}.ll"], rel=1e-12
        )


# ------------------------------------------------------------------ tnbreg
TN = ["x1", "x2", "Intercept", "lnalpha"]


@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("ll0", {}),
        ("ll0_robust", {"vce": "robust"}),
        ("ll0_cluster", {"cluster": "g"}),
    ],
)
def test_tnbreg_matches_stata(S, ldv, key, kwargs):
    # tnbreg cnt x1 x2 if cnt > 0, ll(0) [vce()]. Coefficients 1e-6:
    # observed 2e-7, the distance between two optimisers' stopping points on
    # a likelihood that is flat in lnalpha (its standard error is 0.5).
    fit = sp.tnbreg(ldv[ldv["cnt"] > 0], y="cnt", x=["x1", "x2"], **kwargs)
    _same_fit(fit, S, f"tnbreg.{key}", TN, rtol=1e-6, se_rtol=ML)


def test_tnbreg_likelihood_and_boundary_test_match_stata(S, ldv):
    fit = sp.tnbreg(ldv[ldv["cnt"] > 0], y="cnt", x=["x1", "x2"])
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        S["tnbreg.ll0.ll"], rel=1e-12
    )
    # LR test of alpha = 0, e(chi2_c)
    assert fit.model_info["lr_alpha"]["chibar2"] == pytest.approx(
        S["tnbreg.ll0.chi2_c"], rel=1e-9
    )
    assert fit.model_info["dispersion"] == pytest.approx(
        S["tnbreg.ll0.alpha"], rel=1e-6
    )


def test_tnbreg_constant_dispersion_matches_stata(S, ldv):
    # tnbreg ..., ll(0) dispersion(constant). The intercept is 0.011 and the
    # two optimisers stop 3e-8 apart (7e-8 of its standard error), which is
    # 3e-6 of the coefficient: hence the absolute term. Every other
    # coefficient is within 1e-6 relative, and Stata at nrtolerance(1e-14)
    # agrees throughout (test_w5_causes_parity.py).
    fit = sp.tnbreg(ldv[ldv["cnt"] > 0], y="cnt", x=["x1", "x2"], dispersion="constant")
    _same_fit(
        fit,
        S,
        "tnbreg.ll0_constant",
        ["x1", "x2", "Intercept", "lndelta"],
        rtol=1e-6,
        se_rtol=2e-7,
        atol=1e-7,
    )
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        S["tnbreg.ll0_constant.ll"], rel=1e-12
    )
    assert fit.model_info["lr_alpha"]["chibar2"] == pytest.approx(
        S["tnbreg.ll0_constant.chi2_c"], rel=1e-9
    )


def test_tnbreg_truncation_at_one_against_a_reference_that_wanders(S, ldv):
    """``tnbreg ..., ll(1)`` on the 107 rows above 1.

    Stata's default optimiser walks along a ridge to ``lnalpha`` = 20 and
    stops at a log-likelihood 0.99 below the maximum; with ``difficult`` it
    reaches the point ``sp.tnbreg`` returns. Its standard errors for
    ``ll() > 0`` come from numerical second derivatives and depend on the
    path: a second Stata fit restarted from the first one's ``e(b)``
    reports standard errors up to 2e-3 away from the first. Ours are
    compared with both within that spread, which is the reference's own
    precision.
    """
    fit = sp.tnbreg(ldv[ldv["cnt"] > 1], y="cnt", x=["x1", "x2"], ll=1)
    ll = fit.diagnostics["log_likelihood"]
    assert ll == pytest.approx(S["tnbreg.ll1.ll"], rel=1e-12)
    assert ll == pytest.approx(S["tnbreg.ll1_restart.ll"], rel=1e-12)
    assert S["tnbreg.ll1_default.ll"] < ll - 0.9  # the default run stopped short
    assert S["tnbreg.ll1_default.lnalpha"] > 20
    b1, se1 = _bse(S, "tnbreg.ll1")
    b2, se2 = _bse(S, "tnbreg.ll1_restart")
    np.testing.assert_allclose(fit.params[TN].to_numpy(), b1, rtol=1e-6)
    np.testing.assert_allclose(fit.params[TN].to_numpy(), b2, rtol=1e-6)
    spread = float(np.abs(se1 / se2 - 1).max())
    assert 1e-4 < spread < 5e-3  # Stata against itself
    ours = fit.std_errors[TN].to_numpy()
    assert np.abs(ours / se1 - 1).max() <= spread
    assert np.abs(ours / se2 - 1).max() <= spread


# --------------------------------------------------------------------- mle
def _normal_ll(th, dd):
    xb = th[0] * dd["x1"].to_numpy() + th[1] * dd["x2"].to_numpy() + th[2]
    r = (dd["y"].to_numpy() - xb) / np.exp(th[3])
    return -0.5 * np.log(2 * np.pi) - th[3] - 0.5 * r**2


NORMAL_START = {"x1": 0.0, "x2": 0.0, "_cons": 0.0, "lnsig": 0.0}


@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("oim", {}),
        ("opg", {"vce": "opg"}),
        ("robust", {"vce": "robust"}),
        ("cluster", {"vce": "cluster", "cluster": "g"}),
    ],
)
def test_mle_matches_mlexp(S, ldv, key, kwargs):
    # mlexp (ln(normalden(y, {xb: x1 x2 _cons}, exp({lnsig})))) [, vce()]
    # Coefficients 1e-6: observed 1e-7 relative (4e-8 absolute, 2e-7 of a
    # standard error), where the default tol = 1e-8 of sp.mle stops.
    fit = sp.mle(_normal_ll, NORMAL_START, data=ldv, **kwargs)
    _same_fit(fit, S, f"mlexp.{key}", list(NORMAL_START), rtol=1e-6, se_rtol=2e-7)


def test_mle_normal_model_is_least_squares(S, ldv):
    # the same maximum in closed form: OLS slopes and ln of the ML sigma
    fit = sp.mle(_normal_ll, NORMAL_START, data=ldv)
    X = np.column_stack([ldv["x1"], ldv["x2"], np.ones(len(ldv))])
    beta = np.linalg.lstsq(X, ldv["y"].to_numpy(), rcond=None)[0]
    resid = ldv["y"].to_numpy() - X @ beta
    np.testing.assert_allclose(fit.params.to_numpy()[:3], beta, rtol=1e-6)
    assert fit.params["lnsig"] == pytest.approx(
        0.5 * np.log(np.mean(resid**2)), rel=1e-6
    )
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        S["mlexp.oim.ll"], rel=1e-12
    )


def test_mle_weibull_matches_mlexp(S, ldv):
    # mlexp ({b: x1 _cons} + {lnp} + (exp({lnp}) - 1) * ln(t)
    #        - exp({b:}) * t^exp({lnp}))
    def ll(th, dd):
        t = dd["t"].to_numpy()
        xb = th[0] * dd["x1"].to_numpy() + th[1]
        p = np.exp(th[2])
        return xb + th[2] + (p - 1) * np.log(t) - np.exp(xb) * t**p

    fit = sp.mle(ll, {"x1": 0.0, "_cons": 0.0, "ln_p": 0.0}, data=ldv)
    _same_fit(fit, S, "mlexp.weibull", ["x1", "_cons", "ln_p"])
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        S["mlexp.weibull.ll"], rel=1e-12
    )


# ---------------------------------------------------------------- fracpoly
FP_ROWS = {1: 3, 2: 4, 3: 5}


@pytest.mark.parametrize(
    "key, kwargs, dim",
    [
        ("d2", {}, 2),
        ("d1", {"dimension": 1}, 1),
        ("d3", {"dimension": 3}, 3),
        ("scale_center", {"scale": True, "center": True}, 2),
        ("powers", {"powers": [-1, 0, 2]}, 2),
    ],
)
def test_fracpoly_matches_stata_fp(S, key, kwargs, dim):
    # fp <z>, [dimension() scale center powers()] replace: regress yy <z> x1
    fit = sp.fracpoly("yy ~ x1", _data("fp"), variable="z", **kwargs)
    info = fit.model_info["fp"]
    terms = [f"z_{j}" for j in range(1, dim + 1)]
    # the selected powers, e(fp_fp), and the regression at those powers
    assert info["powers"] == _mat(S, f"fp.{key}.powers", 1, dim)[0].tolist()
    _same_fit(fit, S, f"fp.{key}", terms + ["x1", "Intercept"], rtol=CLOSED)
    assert info["scale_a"] == S[f"fp.{key}.scale_a"]
    assert info["scale_b"] == S[f"fp.{key}.scale_b"]
    assert info["center_mean"] == pytest.approx(S[f"fp.{key}.center_mean"], abs=1e-12)
    assert info["df2"] == S[f"fp.{key}.df2"]
    # the comparison table e(fp_compare): df, deviance, deviance
    # difference, P, residual sd; e(fp_compare_stat): F
    table = info["comparison"]
    rows = FP_ROWS[dim]
    if key == "powers":
        # 1 is not among the candidate powers: Stata then leaves the
        # "linear" row out of its table, sp still reports it
        assert "linear" in table.index
        table = table.drop(index="linear")
        rows -= 1
    ref = _mat(S, f"fp.{key}.compare", rows, 5)
    stat = _mat(S, f"fp.{key}.compare_stat", rows, 1)[:, 0]
    assert len(table) == rows
    np.testing.assert_array_equal(table["df"].to_numpy(), ref[:, 0])
    np.testing.assert_allclose(table["deviance"].to_numpy(), ref[:, 1], rtol=CLOSED)
    np.testing.assert_allclose(
        table["dev_diff"].to_numpy(), ref[:, 2], rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(table["resid_sd"].to_numpy(), ref[:, 4], rtol=CLOSED)
    np.testing.assert_allclose(table["F"].to_numpy()[:-1], stat[:-1], rtol=1e-9)
    # Stata's P is 1 - F(), exact only to 1e-16 absolute (it prints 0 where
    # the tail is 1e-17)
    np.testing.assert_allclose(
        table["pvalue"].to_numpy()[:-1], ref[:-1, 3], rtol=1e-8, atol=1e-15
    )


# --------------------------------------------------------------- cfregress
def test_cfregress_matches_stata_gmm(S):
    """Stata 18.0 has no ``cfregress``; the reference is the estimator's
    just-identified moment system solved by ``gmm, onestep`` (first-stage
    normal equations, and the normal equations of the outcome regression
    on the regressors and the first-stage residuals, the residuals being
    functions of the first-stage coefficients). ``gmm`` differentiates
    numerically, which is the 1e-12 in the standard errors."""
    d = _data("cf")
    endog = {"d1": ["z1", "z2"], "d2": ["z3"]}
    names = ["x", "d1", "d2", "_cons", "cf_d1", "cf_d2"]
    for key, kwargs in (
        ("robust", {}),
        ("cluster", {"vce": "cluster", "cluster": "cl"}),
    ):
        fit = sp.cfregress(d, "y", exog=["x"], endog=endog, **kwargs)
        b, se = _bse(S, f"cf.{key}")
        # e(b): p1 (4), p2 (3), b: x d1 d2 _cons, r1, r2
        np.testing.assert_allclose(fit.params[names].to_numpy(), b[7:], rtol=CLOSED)
        np.testing.assert_allclose(fit.std_errors[names].to_numpy(), se[7:], rtol=1e-9)
        # joint Wald test of r1 = r2 = 0: the test of exogeneity
        test = fit.model_info["endogeneity_test"]
        assert test["chi2"] == pytest.approx(S[f"cf.{key}.exog_chi2"], rel=1e-9)
        assert test["pvalue"] == pytest.approx(S[f"cf.{key}.exog_p"], rel=1e-8)
        # the first stages are part of the system
        first = fit.model_info["first_stage"]
        np.testing.assert_allclose(first["d1"]["params"], b[:4], rtol=CLOSED)
        np.testing.assert_allclose(first["d1"]["se"], se[:4], rtol=1e-9)
        np.testing.assert_allclose(first["d2"]["params"], b[4:7], rtol=CLOSED)
        np.testing.assert_allclose(first["d2"]["se"], se[4:7], rtol=1e-9)


def test_cfregress_one_endogenous_regressor_is_2sls(S):
    d = _data("cf")
    fit = sp.cfregress(d, "y", exog=["x"], endog={"d1": ["z1", "z2"]})
    b, se = _bse(S, "cf.one")  # q1 (4), c: x d1 _cons, s1
    names = ["x", "d1", "_cons", "cf_d1"]
    np.testing.assert_allclose(fit.params[names].to_numpy(), b[4:], rtol=CLOSED)
    np.testing.assert_allclose(fit.std_errors[names].to_numpy(), se[4:], rtol=1e-9)
    assert fit.model_info["endogeneity_test"]["chi2"] == pytest.approx(
        S["cf.one.exog_chi2"], rel=1e-9
    )
    # ivregress 2sls y x (d1 = z1 z2): e(b) is d1, x, _cons
    iv_b, _ = _bse(S, "cf.one_ivregress")
    np.testing.assert_allclose(
        fit.params[["d1", "x", "_cons"]].to_numpy(), iv_b, rtol=CLOSED
    )


# ------------------------------------------------------------------- anova
TERMS = ["C(treat)", "C(dep)", "C(treat):C(dep)", "x"]
R_TERMS = {
    "C(treat)": "treat",
    "C(dep)": "dep",
    "C(treat):C(dep)": "treat:dep",
    "x": "x",
    "Residual": "Residuals",
}


def _anova_vs_r(table, ref):
    for ours, theirs in R_TERMS.items():
        if ours not in table.index:
            continue
        row = ref[theirs]
        assert table.loc[ours, "sum_sq"] == pytest.approx(row["Sum Sq"], rel=CLOSED)
        assert table.loc[ours, "df"] == row["Df"]
        if ours != "Residual":
            assert table.loc[ours, "F"] == pytest.approx(row["F value"], rel=CLOSED)
            assert table.loc[ours, "pvalue"] == pytest.approx(row["Pr(>F)"], rel=1e-9)


def test_anova_types_2_and_3_match_car(R):
    d = _data("anova")
    # car::Anova(lm(y ~ treat * dep + x), type = 2)
    _anova_vs_r(
        sp.anova("y ~ C(treat) * C(dep) + x", data=d, typ=2), R["anova"]["type2"]
    )
    # car::Anova(lm(..., contrasts = contr.sum), type = 3)
    _anova_vs_r(
        sp.anova("y ~ C(treat) * C(dep) + x", data=d, typ=3), R["anova"]["type3"]
    )
    _anova_vs_r(
        sp.anova("y ~ C(treat) * C(dep)", data=d, typ=3),
        R["anova"]["type3_factorial"],
    )
    _anova_vs_r(
        sp.anova("y ~ C(treat) * C(dep)", data=d, typ=2),
        R["anova"]["type2_factorial"],
    )


def test_anova_type_1_follows_the_formula_order_r_reorders(R, S):
    """Sequential sums of squares depend on the order of the terms.

    ``sp.anova`` and Stata's ``anova, sequential`` take the terms as
    written. R's formula parser moves interactions behind every main
    effect, so ``anova(lm(y ~ treat * dep + x))`` is the table of
    ``treat + dep + x + treat:dep``. Both orders are pinned: R's with the
    formula written in R's order, Stata's with the formula as written.
    """
    d = _data("anova")
    r_order = sp.anova("y ~ C(treat) + C(dep) + x + C(treat):C(dep)", data=d, typ=1)
    assert list(r_order.index[:4]) == ["C(treat)", "C(dep)", "x", "C(treat):C(dep)"]
    _anova_vs_r(r_order, R["anova"]["type1"])
    # anova y treat##dep c.x, sequential
    as_written = sp.anova("y ~ C(treat) * C(dep) + x", data=d, typ=1)
    for j, term in enumerate(TERMS, start=1):
        assert as_written.loc[term, "sum_sq"] == pytest.approx(
            S[f"anova.sequential.ss_{j}"], rel=CLOSED
        )
        assert as_written.loc[term, "F"] == pytest.approx(
            S[f"anova.sequential.F_{j}"], rel=CLOSED
        )
    # the x row differs between the two orders by 2% here: not a rounding
    assert abs(as_written.loc["x", "sum_sq"] / r_order.loc["x", "sum_sq"] - 1) > 0.01


@pytest.mark.parametrize(
    "key, formula, terms",
    [
        ("partial", "y ~ C(treat) * C(dep) + x", TERMS),
        ("factorial", "y ~ C(treat) * C(dep)", TERMS[:3]),
    ],
)
def test_anova_partial_sums_of_squares_match_stata(S, key, formula, terms):
    # anova y treat##dep [c.x]: partial (type III) sums of squares
    table = sp.anova(formula, data=_data("anova"))
    for j, term in enumerate(terms, start=1):
        assert table.loc[term, "sum_sq"] == pytest.approx(
            S[f"anova.{key}.ss_{j}"], rel=CLOSED
        )
        assert table.loc[term, "df"] == S[f"anova.{key}.df_{j}"]
        assert table.loc[term, "F"] == pytest.approx(
            S[f"anova.{key}.F_{j}"], rel=CLOSED
        )
    assert table.loc["Residual", "sum_sq"] == pytest.approx(
        S[f"anova.{key}.rss"], rel=CLOSED
    )
    assert table.loc["Residual", "df"] == S[f"anova.{key}.df_r"]
    model = table.attrs["model"]
    assert model["sum_sq"] == pytest.approx(S[f"anova.{key}.mss"], rel=CLOSED)
    assert model["df"] == S[f"anova.{key}.df_m"]
    assert model["F"] == pytest.approx(S[f"anova.{key}.F"], rel=CLOSED)


# ----------------------------------------------------------------- rolling
@pytest.fixture(scope="module")
def series():
    return pd.read_csv(FIX / "dynamic_modelling.csv", float_precision="round_trip")


def _rolling_vs_stata(ours, S, key, names):
    # Stata's window is [start, end] in units of t = 1..n; ours are
    # positions from 0
    np.testing.assert_array_equal(
        ours["start"].to_numpy() + 1, _series(S, f"{key}.start")
    )
    np.testing.assert_array_equal(ours["end"].to_numpy() + 1, _series(S, f"{key}.end"))
    for name in names:
        stata = "cons" if name == "Intercept" else name
        np.testing.assert_allclose(
            ours[name].to_numpy(), _series(S, f"{key}._b_{stata}"), rtol=CLOSED
        )
        np.testing.assert_allclose(
            ours[f"se_{name}"].to_numpy(), _series(S, f"{key}._se_{stata}"), rtol=CLOSED
        )


def test_rolling_matches_stata_rolling(S, series):
    # rolling _b _se, window(36): regress stk mkt x   (125 windows)
    ours = sp.rolling("stk ~ mkt + x", series, window=36)
    assert len(ours) == 125
    _rolling_vs_stata(ours, S, "rolling.w36", ["mkt", "x", "Intercept"])


def test_rolling_step_and_robust_match_stata(S, series):
    # rolling _b _se, window(40) stepsize(7): regress stk mkt, vce(robust)
    # Stata's vce(robust) is HC1
    ours = sp.rolling("stk ~ mkt", series, window=40, step=7, vce="hc1")
    assert len(ours) == 18
    _rolling_vs_stata(ours, S, "rolling.w40s7_robust", ["mkt", "Intercept"])
    # ... regress stk mkt, vce(hc3)
    hc3 = sp.rolling("stk ~ mkt", series, window=40, step=7, vce="hc3")
    for name, stata in (("mkt", "mkt"), ("Intercept", "cons")):
        np.testing.assert_allclose(
            hc3[f"se_{name}"].to_numpy(),
            _series(S, f"rolling.w40s7_hc3._se_{stata}"),
            rtol=CLOSED,
        )


def test_recursive_least_squares_matches_stata(S, series):
    # rolling _b _se, window(30) recursive: regress stk mkt   (131 samples)
    ours = sp.rolling("stk ~ mkt", series, window=30, recursive=True)
    assert len(ours) == 131
    _rolling_vs_stata(ours, S, "rolling.rec30", ["mkt", "Intercept"])


# ---------------------------------------------------------- dispersiontest
@pytest.mark.parametrize("trafo", [None, 1, 2])
@pytest.mark.parametrize("alternative", ["greater", "two.sided", "less"])
def test_dispersiontest_matches_aer(R, trafo, alternative):
    # AER::dispersiontest(glm(y ~ x1 + x2, family = poisson), trafo, alternative)
    # 1e-9: both sides refit the Poisson model (glm with epsilon = 1e-14)
    # and the statistic inherits the rounding of the two fitted means
    ref = R["dispersiontest"][f"{'none' if trafo is None else trafo}|{alternative}"]
    fit = sp.poisson("y ~ x1 + x2", data=_data("counts"))
    out = sp.dispersiontest(fit, trafo=trafo, alternative=alternative)
    assert out["statistic"] == pytest.approx(ref["statistic"], rel=1e-9)
    assert out["pvalue"] == pytest.approx(ref["pvalue"], rel=1e-8)
    assert out["estimate"] == pytest.approx(ref["estimate"], rel=1e-9)
    assert out["estimate_name"] == ref["estimate_name"]


# ----------------------------------------------------- check_zeroinflation
def test_check_zeroinflation_poisson_matches_performance_and_stata(R, S):
    d = _data("zi")
    out = sp.check_zeroinflation(sp.poisson("y ~ x", data=d))
    ref = R["check_zeroinflation"]["poisson"]
    assert out["observed_zeros"] == ref["observed"] == S["zi.observed"]
    # performance::check_zeroinflation reports the expected zeros rounded
    # to an integer and the ratio of that integer to the observed count;
    # sp keeps the unrounded sum of exp(-mu), which is sum(dpois(0, mu))
    assert round(out["predicted_zeros"]) == ref["predicted"]
    assert out["predicted_zeros"] == pytest.approx(ref["predicted_exact"], rel=1e-9)
    assert out["ratio"] == pytest.approx(ref["predicted_exact"] / 106, rel=1e-9)
    assert abs(out["ratio"] - ref["ratio"]) < 0.5 / 106  # the rounding
    assert out["tolerance"] == ref["tolerance"]
    # Stata: poisson y x; predict p0, pr(0); summarize p0 -> r(sum)
    assert out["predicted_zeros"] == pytest.approx(S["zi.poisson.predicted"], rel=1e-9)


def test_check_zeroinflation_negative_binomial_matches_mass_and_stata(R, S):
    d = _data("zi")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nb2 = sp.check_zeroinflation(sp.nbreg("y ~ x", data=d))
        nb1 = sp.check_zeroinflation(sp.nbreg("y ~ x", data=d, dispersion="constant"))
    # MASS::glm.nb, sum(dnbinom(0, size = theta, mu = fitted)): 1e-8, the
    # alternating theta / beta iterations of glm.nb stop 2e-11 away
    # (performance itself simulates this count, so it is not the reference)
    assert nb2["predicted_zeros"] == pytest.approx(
        R["check_zeroinflation"]["nb2"]["predicted_exact"], rel=1e-8
    )
    # Stata: nbreg y x [, dispersion(constant)]; predict p0, pr(0)
    assert nb2["predicted_zeros"] == pytest.approx(S["zi.nb2.predicted"], rel=1e-9)
    assert nb1["predicted_zeros"] == pytest.approx(S["zi.nb1.predicted"], rel=1e-9)
    assert (nb2["model"], nb1["model"]) == ("NB2", "NB1")


# ---------------------------------------------------------------- invlogit
def test_invlogit_matches_plogis_and_stata(R, S):
    x = _data("invlogit")["x"].to_numpy()
    np.testing.assert_array_equal(x, np.array(R["invlogit"]["x"]))
    ours = sp.invlogit(x)
    # R plogis(x): identical doubles on all 166 points on macOS and Linux,
    # including the subnormal tail at -745 and the saturated tail at 700. The
    # exp of the Windows C library differs in the last place on 6 of them.
    np.testing.assert_array_max_ulp(ours, np.array(R["invlogit"]["plogis"]), maxulp=2)
    # Stata invlogit(x): the same to two units in the last place
    stata = _series(S, "invlogit")
    np.testing.assert_allclose(ours, stata, rtol=1e-15, atol=5e-324)


# ------------------------------------------------------------------ ivqreg
@pytest.mark.parametrize("q", [25, 50, 75])
def test_ivqreg_matches_stata_ivqregress_iqr(q):
    """Chernozhukov-Hansen inverse quantile regression, one endogenous
    regressor and one instrument.

    Stata's ``ivqregress iqr`` searches a grid of values of the endogenous
    coefficient inside its dual confidence interval and reports the best
    grid point, so its estimate is only as precise as the grid;
    ``sp.ivqreg`` refines the grid minimum to the root of the instrument's
    coefficient. The comparison is therefore to one grid step of the
    reference: 9e-5 with ``ngrid(2001)`` (observed 4e-7, 4e-5 and 5e-6 at
    the three quantiles) and 6e-3 with the default ``ngrid(30)`` (observed
    3e-3, 2e-3, 3e-4). The other coefficients are functions of the
    endogenous one with slopes below one, so the same bound holds for them.
    Standard errors are not compared: Stata's are analytic (kernel-based),
    ``sp.ivqreg`` offers only the pairs bootstrap.
    """
    ref = _keyed("pc_regression_ivqr_Stata.csv")
    d = pd.read_csv(FIX / "rd_iv_ivqr.csv", float_precision="round_trip")
    fit = sp.ivqreg(d, y="y", endog="d", instruments="z", exog=["x1"], tau=q / 100)
    ours = fit.params[["d", "x1", "Intercept"]].to_numpy()
    gaps = {}
    for grid in (30, 2001):
        key = f"ivqr.g{grid}.q{q}"
        stata = np.array([ref[f"{key}.b_{v}"] for v in ("d", "x1", "cons")])
        step = (ref[f"{key}.dual_hi"] - ref[f"{key}.dual_lo"]) / (grid - 1)
        assert ref[f"{key}.dual_lo"] < ours[0] < ref[f"{key}.dual_hi"]
        assert np.abs(ours - stata).max() <= step, (grid, step)
        gaps[grid] = abs(ours[0] - stata[0])
    assert step < 1e-4  # the fine grid: 2000 steps across about 0.17
    # refining Stata's grid moves it towards sp's root, not away from it
    assert gaps[2001] < 0.2 * gaps[30]


# ------------------------------------------------------------------- snaft
@pytest.fixture(scope="module")
def snaft_fit():
    return sp.snaft(
        _data("snaft"),
        duration="survtime",
        event="death",
        treat="qsmk",
        horizon=120,
        propensity="p_qsmk",
    )


def test_snaft_statistic_matches_the_books_estimating_function(R, snaft_fit):
    # Hernan & Robins, What If, Program 17.5 (the R program's sumeef, run
    # by _generate_pc_regression_R.R on the same 318 rows and the same
    # propensity column): 16 values of psi on both sides of zero and next
    # to the confidence limits. Sums of 318 terms: 1e-12.
    ref = R["snaft"]
    assert snaft_fit.n == ref["n"] == 318
    got = [snaft_fit.statistic(v) for v in ref["grid"]]
    np.testing.assert_allclose(got, ref["statistic"], rtol=1e-12)


def test_snaft_minimum_and_confidence_set_match_the_books_search(R, snaft_fit):
    """The statistic is a step function of psi. The book minimises it with
    ``optimize`` and finds the limits on a grid of step 1e-4;
    ``sp.snaft`` returns the exact jump points. So the comparison is of
    intervals: R's values lie inside ours, within one grid step of the
    ends."""
    ref = R["snaft"]
    step = ref["fine_step"]
    assert snaft_fit.objective == pytest.approx(ref["optimize_objective"], rel=1e-12)
    assert snaft_fit.objective == pytest.approx(ref["fine_min"], rel=1e-12)
    lo, hi = snaft_fit.psi_set
    assert lo <= ref["optimize_psi"] <= hi
    assert lo <= ref["fine_argmin_lo"] < lo + step
    assert hi - step < ref["fine_argmin_hi"] <= hi
    ci_lo, ci_hi = snaft_fit.ci
    # the grid points with a statistic below qchisq(0.95, 1)
    assert ci_lo <= ref["fine_ci_lo"] < ci_lo + step
    assert ci_hi - step < ref["fine_ci_hi"] <= ci_hi
    # the jump points are log(T / 120) of single deaths
    assert ci_lo == pytest.approx(np.log(96 / 120), abs=1e-12)
