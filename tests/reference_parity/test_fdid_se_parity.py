"""The two standard errors of ``sp.synth(method="fdid")``.

``placebo=False`` is the formula of Li (2024) and is compared with Stata
``fdid`` 1.0.2 run on ``california_prop99.csv`` (``_fixtures/_generate_fdid.do``)
for three choices of outcome, unit and year; 1e-10 (observed 2e-14). The default is the
spread of the in-space placebos, another quantity that Stata does not print.
The guide says how they differ, and the simulation here holds what it says.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.synth.fdid import fdid

FX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FX / "fdid_Stata.csv")


@pytest.fixture(scope="module")
def panel():
    root = Path(__file__).resolve().parents[2]
    d = pd.read_csv(root / "src/statspai/datasets/data/california_prop99.csv")
    return d.sample(frac=1, random_state=0)  # rows in random order


def _args(row):
    return dict(
        outcome=row.outcome,
        unit="state",
        time="year",
        treated_unit=row.unit,
        treatment_time=row.start,
        method="fdid",
    )


@pytest.mark.parametrize("i", range(len(STATA)))
def test_without_placebos_it_is_stata_fdid(panel, i):
    row = STATA.iloc[i]
    fit = sp.synth(panel, placebo=False, **_args(row))
    np.testing.assert_allclose(
        [fit.estimate, fit.se, *fit.ci], [row.att, row.se, row.ll, row.ul], rtol=1e-10
    )
    info = fit.model_info
    assert info["selected_donors"] == row.donors.rstrip(",").split(";")
    y = panel[(panel.state == row.unit) & (panel.year < row.start)][row.outcome]
    np.testing.assert_allclose(1 - info["pre_rmspe"] ** 2 / np.var(y), row.r2)


def test_default_is_the_spread_of_the_placebos(panel):
    row = STATA.iloc[0]
    fit = sp.synth(panel, **_args(row))
    np.testing.assert_allclose(fit.estimate, row.att, rtol=1e-10)
    att = fit.model_info["placebo_results"]["att"]
    assert len(att) == 38
    np.testing.assert_allclose(fit.se, att.std(ddof=1), rtol=1e-12)
    rank = 1 + int((att.abs() >= abs(fit.estimate)).sum())
    assert fit.pvalue == pytest.approx(rank / 39)
    # the numbers of the guide
    assert (round(fit.se, 2), round(row.se, 2)) == (9.94, 0.46)
    assert round(fit.pvalue, 2) == 0.13


def test_geolift_reports_the_formula_unless_asked(panel):
    row = STATA.iloc[0]
    w = dict(outcome="cigsale", geo="state", time="year", treatment_time=1989)
    w.update(treated_geos="California", method="fdid")
    np.testing.assert_allclose(sp.geolift(panel, **w).se, row.se, rtol=1e-10)
    asked = sp.geolift(panel, placebo=True, **w).se
    np.testing.assert_allclose(asked, sp.synth(panel, **_args(row)).se, rtol=1e-12)


def _sample(rng, rho, donors=15, before=20, after=10):
    """Every unit has its own level, a common random walk and AR(1) errors of
    variance one; the effect on unit 0 is 1."""
    periods, burn = before + after, 50
    walk = np.cumsum(rng.normal(size=periods))
    x = rng.normal(size=(donors + 1, periods + burn))
    for t in range(1, periods + burn):
        x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho**2) * x[:, t]
    y = rng.normal(0, 3, (donors + 1, 1)) + walk + x[:, burn:]
    y[0, before:] += 1
    return pd.DataFrame(
        {
            "u": np.repeat(np.arange(donors + 1), periods),
            "t": np.tile(np.arange(periods), donors + 1),
            "y": y.ravel(),
        }
    )


def test_coverage_of_the_two_intervals():
    """150 samples with autocorrelation 0.8 (1,000 gave 0.94 and 0.37). The
    bounds are more than five binomial standard errors from those."""
    rng = np.random.default_rng(2024)
    how = dict(outcome="y", unit="u", time="t", treated_unit=0, treatment_time=20)
    hit = {True: 0, False: 0}
    n = 150
    for _ in range(n):
        d = _sample(rng, 0.8)
        for placebo in hit:
            lo, hi = fdid(d, placebo=placebo, **how).ci
            hit[placebo] += lo <= 1 <= hi
    assert hit[True] / n > 0.84
    assert hit[False] / n < 0.58
