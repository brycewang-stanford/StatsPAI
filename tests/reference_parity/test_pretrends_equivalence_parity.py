"""``sp.pretrends_equivalence`` (the public entry point) against R ``fect``.

``test_fect_equivalence_parity.py`` pins the private routine
``statspai.did._equivalence.pretrend_equivalence``. This module calls the
public function on a result object that carries ``fect``'s own pre-period
estimates and their bootstrap covariance, so what is compared with
``fect::fect(...)$test.out`` is everything the user-facing call does: reading
the event-study moments, dropping the earliest pre-period, taking the number
of treated units and computing the three tests.

Fixture: ``_fixtures/fect_equivalence_R.json`` (R 4.5.2, ``fect`` 2.4.1,
``method = "fe"``, 200 bootstrap draws on a 120-unit staggered panel): ten
pre-period ATTs, their bootstrap draws, ``N_bar`` and ``test.out``.

Layout of the result handed to the function
-------------------------------------------
An ``aggte(type='dynamic')``-shaped result: relative times ``-11 .. 0``,
``model_info['vcov']`` the joint covariance. The function drops the earliest
pre-period (``fect`` does the same when the window covers every pre-period),
so the ten ``fect`` coefficients sit at ``-10 .. -1`` and the rows at ``-11``
and ``0`` are placeholders that must not enter any statistic; the test puts
values there that would move every number if they did.

One documented difference
-------------------------
The F equivalence p-value is a non-central F probability. R's ``pf(ncp=)``
uses the AS 226 / 310 series with an absolute error bound near 1e-9 and
returns 2.41812e-05; the Poisson mixture of incomplete beta functions that
defines the distribution, summed directly in double precision, gives
2.41814e-05, and SciPy agrees with that sum to 1e-15. StatsPAI's value is
held to the series at 1e-12 relative and to ``fect``'s at R's own error
bound (1e-9 absolute, 9.4e-6 relative here).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.core.results import CausalResult

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "fect_equivalence_R.json").read_text(encoding="utf-8"))
EXPECT = REF["expect"]

# Quadratic form, F and normal tails in double precision on both sides:
# observed 5e-15.
RTOL = 1e-10


def _fect_shaped_result(first: float = 0.123, post: float = 0.5) -> CausalResult:
    est = np.asarray(REF["pre_est"], dtype=float)
    cov = np.cov(np.asarray(REF["boot"], dtype=float))  # fect's bootstrap draws
    k = est.size
    beta = np.concatenate([[first], est, [post]])
    vcov = np.zeros((k + 2, k + 2))
    vcov[0, 0] = 7.0
    vcov[1 : k + 1, 1 : k + 1] = cov
    vcov[-1, -1] = 3.0
    detail = pd.DataFrame(
        {
            "relative_time": np.arange(-(k + 1), 1),
            "att": beta,
            "se": np.sqrt(np.diag(vcov)),
        }
    )
    return CausalResult(
        method="fect (moments from R)",
        estimand="ATT",
        estimate=post,
        se=float(np.sqrt(vcov[-1, -1])),
        pvalue=0.5,
        ci=(0.0, 1.0),
        alpha=0.05,
        n_obs=120 * 15,
        detail=detail,
        model_info={
            "vcov": vcov,
            "aggregation": "dynamic",
            "n_units": int(REF["N_bar"]),
        },
    )


@pytest.fixture(scope="module")
def eq():
    return sp.pretrends_equivalence(
        _fect_shaped_result(),
        f_threshold=REF["f_threshold"],
        tost_threshold=REF["tost_threshold"],
    )


def test_joint_f_test_matches_fect(eq):
    assert eq.f_stat == pytest.approx(EXPECT["f_stat"], rel=RTOL)
    assert eq.f_pvalue == pytest.approx(EXPECT["f_p"], rel=RTOL)
    assert (eq.df1, eq.df2, eq.n_bar) == (EXPECT["df1"], EXPECT["df2"], REF["N_bar"])


def test_tost_matches_fect(eq):
    assert eq.tost_pvalue == pytest.approx(EXPECT["tost_equiv_p"], rel=RTOL)


def test_f_equivalence_pvalue_matches_fect_within_r_series_error(eq):
    assert eq.f_equivalence_pvalue == pytest.approx(EXPECT["f_equiv_p"], abs=1e-9)


def test_f_equivalence_pvalue_is_the_poisson_beta_series(eq):
    """Independent evidence for the side StatsPAI is on.

    The non-central F distribution function is a Poisson(ncp / 2) mixture of
    regularised incomplete beta functions. Every term is positive, so the
    direct sum is accurate to rounding.
    """
    k, df2 = EXPECT["df1"], EXPECT["df2"]
    ncp = REF["N_bar"] * REF["f_threshold"]
    x = k * EXPECT["f_stat"] / (k * EXPECT["f_stat"] + df2)
    j = np.arange(600)
    series = float(
        np.sum(stats.poisson.pmf(j, ncp / 2) * special.betainc(k / 2 + j, df2 / 2, x))
    )
    assert eq.f_equivalence_pvalue == pytest.approx(series, rel=1e-12)
    # R's value is 9.4e-6 away in relative terms: further than the series
    # is from ours by seven orders of magnitude, inside R's stated error.
    assert abs(EXPECT["f_equiv_p"] - series) == pytest.approx(2.2777e-10, rel=1e-3)


def test_placeholder_periods_do_not_enter(eq):
    """The earliest pre-period and the post period carry no weight."""
    other = sp.pretrends_equivalence(
        _fect_shaped_result(first=-40.0, post=9.0),
        f_threshold=REF["f_threshold"],
        tost_threshold=REF["tost_threshold"],
    )
    assert other.f_stat == eq.f_stat
    assert other.tost_pvalue == eq.tost_pvalue
    assert list(eq.event_times) == list(range(-10, 0))


def test_equals_the_routine_the_other_module_pins(eq):
    from statspai.did._equivalence import pretrend_equivalence

    direct = pretrend_equivalence(
        pre_estimates=np.asarray(REF["pre_est"], dtype=float),
        pre_cov=np.cov(np.asarray(REF["boot"], dtype=float)),
        n_bar=int(REF["N_bar"]),
        f_threshold=float(REF["f_threshold"]),
        tost_threshold=float(REF["tost_threshold"]),
    )
    assert direct.f_stat == pytest.approx(eq.f_stat, rel=1e-13)
    assert direct.f_equivalence_pvalue == pytest.approx(
        eq.f_equivalence_pvalue, rel=1e-13
    )
    assert direct.tost_pvalue == pytest.approx(eq.tost_pvalue, rel=1e-13)
