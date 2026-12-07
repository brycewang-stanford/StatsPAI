"""``sp.snaft`` against the Stata 18 run of *What If* Program 17.5.

Stata (``chapter17.do``): ``logistic qsmk <covariates>``, ``predict
p_qsmk, pr`` (stored as float), keep the 318 deaths with survtime <= 120,
and evaluate the book's Mata estimating function ``sumeef_est``. The
values below are its output. The propensity is rounded to float here for
the same bytes.

The statistic is a step function; Stata's ``optimize()`` stopped at
psi = -0.0450169, inside the minimising interval, and its confidence
limits come from stepping 1e-4 from there until the statistic reaches
3.84, so they lie within 1e-4 outside the exact jump points ``sp.snaft``
returns.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

X5 = (
    "sex + race + age + I(age**2) + C(education) + smokeintensity"
    " + I(smokeintensity**2) + smokeyrs + I(smokeyrs**2) + C(exercise)"
    " + C(active) + wt71 + I(wt71**2)"
)


@pytest.fixture(scope="module")
def deaths() -> pd.DataFrame:
    df = sp.datasets.nhefs()
    df["survtime"] = np.where(df.death == 1, (df.yrdth - 83) * 12 + df.modth, 120.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.asarray(sp.logit("qsmk ~ " + X5, data=df).predict(df), float)
    df["p_qsmk"] = p.astype(np.float32).astype(float)  # Stata predict: float
    return df[(df.death == 1) & (df.survtime <= 120)]


@pytest.fixture(scope="module")
def fit(deaths):
    return sp.snaft(
        deaths,
        duration="survtime",
        event="death",
        treat="qsmk",
        horizon=120,
        propensity="p_qsmk",
    )


def test_statistic_on_the_books_grid(fit):
    stata = [
        2.256358925596774867,
        0.2311706099327463515,
        0.0021517045612841784,
        0.0574833177164666975,
        0.0574833177164666975,
        0.180126070260150678,
        1.003410888485609442,
    ]
    grid = [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]
    got = [fit.statistic(v) for v in grid]
    np.testing.assert_allclose(got, stata, rtol=1e-12)  # same bytes, sums only


def test_minimum_and_confidence_set(fit):
    assert fit.n == 318
    assert fit.objective == pytest.approx(0.0021517045612841784, rel=1e-12)
    lo, hi = fit.psi_set
    assert lo <= -0.0450169071847140237 <= hi  # Stata's optimize() stop
    # the report's grid: minimum on [-0.0512, -0.0426]
    assert lo == pytest.approx(-0.0512, abs=1e-4)
    assert hi == pytest.approx(-0.0426, abs=1e-4)
    # Stata stepped 1e-4 past the exact jump point
    assert -0.2232169071847054931 <= fit.ci[0] < -0.2232169071847054931 + 1e-4
    assert 0.3331830928152658688 - 1e-4 < fit.ci[1] <= 0.3331830928152658688
    # the jump points are log(T / 120) values of single deaths
    assert fit.ci[0] == pytest.approx(np.log(96 / 120), abs=1e-12)
