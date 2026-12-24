"""``sp.discrete_hazard`` against Stata's SSC commands ``pgmhaz8`` 2.1.1
(gamma frailty) and ``hshaz`` 1.2.0 (mass points) by S. P. Jenkins.

Fixture: ``_fixtures/_generate_discrete_hazard.do`` on Stata's cancer data
(48 spells) and on 500 simulated spells with two outcomes. Both commands
differentiate numerically: their coefficients and standard errors carry
that error, largest in the 48 spells, where the likelihood is flattest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._exact_derivs import hessian, maximise

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "discrete_hazard_stata.csv")
REF["value"] = pd.to_numeric(REF["value"], errors="coerce")
TERMS = {
    "logt": "log(_period)",
    "ln_varg": "ln_varg",
    "m2": "m2",
    "logitp2": "logit_p2",
}


def _fit(spec):
    kind, name = spec.split("_")
    kw = {"frailty": "gamma"} if kind == "gamma" else {"frailty": "mass_points"}
    if kind == "hs3":
        kw["n_points"] = 3
    file = "discrete_hazard_data.csv" if name == "cancer" else "discrete_hazard_sim.csv"
    formula = {
        "cancer": "studytime + died ~ drug + age",
        "sim": "weeks + exit ~ x1 + x2",
        "gsim": "gweeks + gexit ~ x1 + x2",
    }[name]
    return sp.discrete_hazard(
        formula, data=pd.read_csv(FIX / file), baseline="log", **kw
    )


def _want(spec, stat):
    q = REF[(REF["spec"] == spec) & (REF["stat"] == stat)]
    return q.set_index("term")["value"]


# (relative tolerance of b, of se), above the largest observed difference:
# cancer 5e-6 / 3e-5, hs2_gsim 1.3e-6 / 4.6e-6, the others 2e-7 / 7e-7
TOL = {
    "gamma_cancer": (1e-5, 1e-5),
    "hs2_cancer": (1e-5, 5e-5),
    "hs2_gsim": (2e-6, 1e-5),
    "gamma_gsim": (1e-6, 1e-6),
    "hs2_sim": (1e-6, 1e-6),
}


@pytest.mark.parametrize("spec", list(TOL))
def test_estimates(spec):
    fit = _fit(spec)
    assert fit.model_info["converged"]
    b, se, e = _want(spec, "b"), _want(spec, "se"), _want(spec, "e")
    assert len(b) == len(fit.params)
    tol_b, tol_se = TOL[spec]
    for term in b.index:
        eq, name = term.split(":")
        key = TERMS.get(eq, TERMS.get(name, name))
        assert fit.params[key] == pytest.approx(b[term], rel=tol_b), term
        assert fit.std_errors[key] == pytest.approx(se[term], rel=tol_se), term
    info = fit.model_info
    assert info["ll"] == pytest.approx(e["ll"], rel=1e-12)
    assert info["ll_no_frailty"] == pytest.approx(e["ll_nofr"], rel=1e-12)
    assert info["n_subjects"] == e["N_spell"] and fit.data_info["nobs"] == e["N"]
    table = fit.frailty_distribution
    if spec.startswith("gamma"):
        assert table.loc["variance", "estimate"] == pytest.approx(e["gammav"], rel=1e-5)
        assert table.loc["variance", "se"] == pytest.approx(e["se_gammav"], rel=1e-5)
        assert info["lr_pvalue"] == pytest.approx(e["lltest_p"], rel=1e-9)
    else:
        assert table.loc["Pr(type2)", "estimate"] == pytest.approx(e["pr2"], rel=2e-6)
        assert table.loc["Pr(type1)", "se"] == pytest.approx(e["se_pr1"], rel=2e-5)


def _likelihood(spec):
    """The two likelihoods written out, in the order of the Stata estimates:
    the coefficients of drug/x1, age/x2, log period and the constant, then
    ``ln_varg``, or ``m2`` and ``logitp2``."""
    kind, name = spec.split("_")
    time, event, x, file = {
        "cancer": ("studytime", "died", ["drug", "age"], "discrete_hazard_data.csv"),
        "sim": ("weeks", "exit", ["x1", "x2"], "discrete_hazard_sim.csv"),
        "gsim": ("gweeks", "gexit", ["x1", "x2"], "discrete_hazard_sim.csv"),
    }[name]
    d = pd.read_csv(FIX / file)
    T, dead, X = d[time].to_numpy(int), d[event].to_numpy() == 1, d[x].to_numpy(float)
    period = np.arange(1, T.max() + 1)
    alive = period <= T[:, None]
    logt = np.log(period)

    def loglik(v):
        hazard = np.exp(X @ v[:2] + v[3])[:, None] * np.exp(v[2] * logt)
        after = (hazard * alive).sum(axis=1)  # integrated hazard at T
        before = after - hazard[np.arange(len(T)), T - 1]
        if kind == "gamma":
            var = np.exp(v[4])

            def surv(H):
                return (1 + var * H) ** (-1 / var)

        else:
            p2 = 1 / (1 + np.exp(-v[5]))

            def surv(H):
                return (1 - p2) * np.exp(-H) + p2 * np.exp(-np.exp(v[4]) * H)

        return np.log(np.where(dead, surv(before) - surv(after), surv(after))).sum()

    return loglik


@pytest.mark.parametrize("spec", list(TOL))
def test_gap_is_the_numerical_derivatives_of_the_reference(spec):
    """With exact derivatives of the likelihood written out here: it is
    Stata's at Stata's estimates, Newton steps from there end at ours, and our
    standard errors are those of its Hessian."""
    loglik, b = _likelihood(spec), _want(spec, "b")
    assert loglik(b.to_numpy()) == pytest.approx(_want(spec, "e")["ll"], rel=1e-12)
    top = maximise(loglik, b.to_numpy())
    se = np.sqrt(np.diag(np.linalg.inv(-hessian(loglik, top))))
    fit = _fit(spec)
    for j, term in enumerate(b.index):
        eq, name = term.split(":")
        key = TERMS.get(eq, TERMS.get(name, name))
        assert abs(fit.params[key] - top[j]) < 1e-7 * se[j], term
        assert fit.std_errors[key] == pytest.approx(se[j], rel=1e-7), term


def test_zero_gamma_variance():
    """pgmhaz8 stops at a variance of 3e-8 with a standard error of 864 for
    its log; here the fit is the model without heterogeneity."""
    with pytest.warns(UserWarning, match="boundary"):
        fit = _fit("gamma_sim")
    e = _want("gamma_sim", "e")
    assert e["gammav"] < 1e-6
    assert fit.frailty_distribution.loc["variance", "estimate"] == 0.0
    assert fit.model_info["ll"] == pytest.approx(e["ll"], abs=1e-6)
    assert fit.model_info["lr_pvalue"] == 1.0


def test_three_mass_points_reach_a_higher_likelihood():
    """hshaz, nmp(3) from its default start converges to a local maximum
    (a duplicated mass point, the two-point fit); the grid of starts here
    finds one 3.9 log-likelihood units higher."""
    e = _want("hs3_cancer", "e")
    two = _want("hs2_cancer", "e")
    assert e["ll"] == pytest.approx(two["ll"], abs=1e-6)
    assert _fit("hs3_cancer").model_info["ll"] > e["ll"] + 3.8


def test_without_heterogeneity_is_cloglog():
    """The same person-period rows through sp.cloglog."""
    sim = pd.read_csv(FIX / "discrete_hazard_sim.csv")
    fit = sp.discrete_hazard(
        "weeks + exit ~ x1 + x2", data=sim, baseline="log", frailty="none"
    )
    rows = sim.loc[sim.index.repeat(sim["weeks"])].copy()
    rows["t"] = rows.groupby("id").cumcount() + 1
    rows["y"] = ((rows["t"] == rows["weeks"]) & (rows["exit"] == 1)).astype(int)
    rows["lt"] = np.log(rows["t"])
    glm = sp.cloglog("y ~ x1 + x2 + lt", data=rows)
    np.testing.assert_allclose(fit.params, glm.params, rtol=1e-6)
    assert fit.model_info["ll"] == pytest.approx(
        _want("hs2_sim", "e")["ll_nofr"], rel=1e-12
    )
