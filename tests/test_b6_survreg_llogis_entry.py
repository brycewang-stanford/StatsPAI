"""sp.survreg: log-logistic with delayed entry, and the convergence flag.

Jones et al., *Applied Health Economics*, section 6.8 (StatsPAI 1.48.0
problem report A1): ``sp.survreg(dist="loglogistic")`` with
``Surv(age, lifespan, death)`` stopped 132 log-likelihood units below the
maximum, with ``sick`` run off to -4.5 and its variance singular, and still
said ``converged=True``. From the zero start BFGS's first line search
throws a coefficient into the region where the log-logistic hazard is
``1 / (sigma t)`` whatever ``x'b``; there the likelihood is flat in it.
The fix starts the full model from the constant-only fit (Stata's streg
route) and reports ``converged=False`` when the information matrix is not
positive definite.

The HALS sample cannot be redistributed; the fixture is a synthetic sample
of the same shape on which 1.49 failed the same way (ll -2814.03 against
the maximum -2753.32, ``sick`` -5.4e7). Reference: Stata 18 MP,
``_fixtures/_generate_b6_survreg_llogis_Stata.do``.
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning
from statspai.survival.models import _information_defect

_FIX = pathlib.Path(__file__).parent / "reference_parity" / "_fixtures"

# streg sick retd male lnage, d(loglogistic) nrtolerance(1e-13)
#   tolerance(1e-13) ltolerance(1e-15)   [Stata 18 MP]
STATA_B = {
    "sick": -0.178318427501704263,
    "retd": -0.0113209259091575885,
    "male": -0.058670209177781471,
    "lnage": -0.0151726671290744204,
    "_cons": 4.543364590172404682,
    "log(sigma)": -2.455235466244751752,  # /lngamma
}
STATA_SE = {
    "sick": 0.0403713004420077834,
    "retd": 0.0170731051397800329,
    "male": 0.0133448520345719433,
    "lnage": 0.0697850269938383172,
    "_cons": 0.2893660677755474087,
    "log(sigma)": 0.053381977533843189,
}
STATA_LL = 471.9909812199175576  # e(ll), log-time scale


@pytest.fixture(scope="module")
def llogis_fit():
    df = pd.read_csv(_FIX / "b6_survreg_llogis_entry.csv")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sp.survreg(
            "Surv(age, lifespan, death) ~ sick + retd + male + lnage",
            df,
            dist="loglogistic",
        )
    return r, caught


def test_llogis_delayed_entry_matches_stata(llogis_fit):
    r, caught = llogis_fit
    for name, b in STATA_B.items():
        assert r.params[name] == pytest.approx(b, rel=1e-6), name
    for name, se in STATA_SE.items():
        assert r.std_errors[name] == pytest.approx(se, rel=1e-6), name
    assert r.model_info["ll_log_time"] == pytest.approx(STATA_LL, rel=1e-10)
    assert r.model_info["converged"] is True
    assert r.model_info["non_concave_params"] == []
    assert not [w for w in caught if issubclass(w.category, ConvergenceWarning)]


def test_no_finite_mle_is_not_reported_as_converged():
    # No event among g == 1: the likelihood of those rows is sum log S(t),
    # which rises towards 0 as the AFT coefficient of g goes to +inf, so
    # there is no finite maximum. (Stata 18 streg reports converged=1 here
    # with g = 26.45, SE 875; 1.49 reported converged=True with g = 33.)
    rng = np.random.default_rng(3)
    n = 300
    x = rng.normal(size=n)
    g = (rng.random(n) < 0.15).astype(float)
    t = np.exp(1.0 + 0.5 * x + 0.8 * rng.logistic(size=n))
    d = (rng.random(n) < 0.7).astype(int)
    d[g == 1] = 0
    df = pd.DataFrame({"t": t, "d": d, "x": x, "g": g})
    for dist in ("loglogistic", "weibull"):
        with pytest.warns(ConvergenceWarning, match=r"\['g'\]"):
            r = sp.survreg("Surv(t, d) ~ x + g", df, dist=dist)
        assert r.model_info["converged"] is False, dist
        assert r.model_info["non_concave_params"] == ["g"], dist


def test_information_defect_identities():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(5, 5))
    info = M @ M.T + 5 * np.eye(5)  # positive definite
    scales = np.array([1.0, 0.2, 3.0, 50.0, 1.0])
    assert _information_defect(-info, np.ones(5)) == []
    # invariant to the units of a regressor: rescale column 3 by 1000
    D = np.diag([1.0, 1.0, 1.0, 1000.0, 1.0])
    assert _information_defect(-(D @ info @ D), scales * np.diag(D)) == []
    # a parameter with zero curvature (a coefficient run off a ridge)
    flat = info.copy()
    flat[2, :] = flat[:, 2] = 0.0
    assert _information_defect(-flat, np.ones(5)) == [2]
    # a saddle: negative curvature in one direction
    saddle = info.copy()
    saddle[4, 4] = -1.0
    saddle[4, :4] = saddle[:4, 4] = 0.0
    assert _information_defect(-saddle, np.ones(5)) == [4]
    nonfinite = info.copy()
    nonfinite[0, 1] = np.nan
    assert _information_defect(-nonfinite, np.ones(5)) == [0, 1, 2, 3, 4]
