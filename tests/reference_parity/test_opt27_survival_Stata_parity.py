"""``sp.stintreg(epsilon=)`` against Stata 18 ``stintreg, epsilon()``, and
the stopping rules of the survival estimators.

Fixture: ``_fixtures/_generate_opt27_stintreg.do``. Stata reads an interval
narrower than ``epsilon`` as an exact time at its lower end.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning

FX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FX / "opt27_stintreg_stata.csv", encoding="utf-8")


METRIC = {"weibull": "ph", "lognormal": "aft"}


@pytest.mark.parametrize("epsilon", sorted(STATA["epsilon"].unique()))
@pytest.mark.parametrize("dist", ["weibull", "lognormal"])
def test_stintreg_epsilon(dist, epsilon):
    d = pd.read_csv(FX / "stintreg_data.csv", encoding="utf-8")
    fit = sp.stintreg(
        "lo + hi ~ x1 + x2", data=d, dist=dist, metric=METRIC[dist], epsilon=epsilon
    )
    ref = STATA[(STATA["dist"] == dist) & (STATA["epsilon"] == epsilon)]
    ref = ref.set_index(["stat", "term"])["value"]
    ancillary = {"weibull": "/ln_p", "lognormal": "/lnsigma"}[dist]
    theirs = ["lo:x1", "lo:x2", "lo:_cons", ancillary]
    ours = ["x1", "x2", "_cons", fit.params.index[-1]]
    b, se = (ref[k][theirs].to_numpy() for k in ("b", "se"))
    np.testing.assert_allclose(fit.params[ours] / se, b / se, atol=1e-6)
    np.testing.assert_allclose(fit.std_errors[ours], se, rtol=1e-6)
    ll = fit.model_info["ll_log_time"]  # the scale Stata prints
    np.testing.assert_allclose(ll, ref["ll"].iloc[0], rtol=1e-9)
    # the option reclassifies rows here: 39 exact times without it
    assert fit.model_info["n_uncensored"] == ref["n_exact"].iloc[0] > 39


def _same(got, want):
    (b, se), (b0, se0) = ([np.asarray(v, dtype=float) for v in r] for r in (got, want))
    np.testing.assert_allclose(b / se0, b0 / se0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(se, se0, rtol=1e-6)


def test_mestreg_search_stops_at_the_optimum_or_says_so():
    """More steps change nothing; too few are reported."""
    d = pd.read_csv(FX / "survival_models_data.csv", encoding="utf-8")
    a, b = (
        sp.mestreg("t ~ x1 + x2", d, event="e", group="g", **kw)
        for kw in ({}, {"maxiter": 2000})
    )
    _same((b.params, b.std_errors), (a.params, a.std_errors))
    with pytest.warns(ConvergenceWarning):
        sp.mestreg("t ~ x1 + x2", d, event="e", group="g", maxiter=1)


def test_cox_frailty_search_stops_at_the_optimum_or_says_so():
    f = pd.read_csv(FX / "survival_epi_frailty.csv", encoding="utf-8")
    args = ("time + event ~ x1 + x2", f, "cid")
    a = sp.cox_frailty(*args)
    for more in (dict(maxiter=1000, tol=1e-13), dict(tol=1e-8)):
        b = sp.cox_frailty(*args, **more)
        _same((b.beta, b.se), (a.beta, a.se))
        np.testing.assert_allclose(b.theta, a.theta, rtol=1e-6)
    # with the variance fixed at zero the search is the Cox one, whose
    # early stop used to go unreported
    for theta in (0.0, 0.5):
        with pytest.warns(RuntimeWarning, match="did not converge"):
            sp.cox_frailty(*args, theta=theta, maxiter=1)
        # the rule does not depend on the unit of a covariate
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            c = sp.cox_frailty(args[0], f.assign(x1=f["x1"] * 1e-8), "cid", theta=theta)
        b = sp.cox_frailty(*args, theta=theta)
        unit = np.array([1e-8, 1.0])
        _same((np.asarray(c.beta) * unit, np.asarray(c.se) * unit), (b.beta, b.se))


def test_finegray_search_stops_at_the_optimum_or_says_so():
    c = pd.read_csv(FX / "survival_epi_cr.csv", encoding="utf-8")
    args = (c, "time", "status", ["x1", "x2"])
    a, b = sp.finegray(*args), sp.finegray(*args, max_iter=1000, tol=1e-13)
    _same((b.params, b.std_errors), (a.params, a.std_errors))
    with pytest.warns(RuntimeWarning, match="did not converge"):
        sp.finegray(*args, max_iter=1)
