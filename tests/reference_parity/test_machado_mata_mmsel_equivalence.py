"""``sp.machado_mata`` against Stata ``mmsel`` (SSC), both simulated.

``test_nonpar1_decomp_parity.py`` compares the function with the exact limit
of its simulation (Stata ``cdeco``). ``mmsel`` simulates the same
decomposition: quantile regressions of either group, conditional quantiles at
randomly drawn covariate rows and percentiles, sample quantiles of the pooled
draws, and the split of the gap with the men's coefficients as the reference
(``reference=0`` here: men's coefficients on women's covariates).

One convention differs. ``mmsel`` draws from the percentiles 0.01, ...,
0.99, which leaves out the outer 1% of the conditional distribution;
``sp.machado_mata`` uses the midpoints 0.005, ..., 0.995, the grid of the
Chernozhukov, Fernandez-Val and Melly programs. The two limits are 0.2 to 0.3
sampling standard errors apart at the 5% and 95% quantiles, so the default
call does not have ``mmsel``'s target. The comparison therefore runs the
public function on ``mmsel``'s grid.

**Plan, written before the two sides were run** (a pilot run of ``mmsel``
under another seed gave the replication noise, the pilot's values being
unused):

* ``dq_wage.csv`` (500 men, 500 women); overall gap, explained and
  unexplained part at 5%, 10%, ..., 95%.
* Stata: 400 repetitions of 5,000 draws. StatsPAI: 100 seeds
  ``1000 + 100000 k`` of 50,000 draws.
* Overall gap and unexplained part: margin 0.1 sampling standard errors (100
  stratified bootstrap resamples of the exact limit), two one-sided Welch
  tests at 5%, all 38 cells have to pass (grade T3).
* Explained part: its sampling standard error is less than half as large
  while the simulation noise is the same, so 400 repetitions cannot resolve
  a tenth of it. It is only a screen: no cell further than 4.5 simulation
  standard errors.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
FILES = {
    "py": "mmsel_seed_py.json",
    "Stata": "mmsel_seed_Stata.csv",
    "data": "dq_wage.csv",
}
PY = json.loads((_FIX / FILES["py"]).read_text(encoding="utf-8"))
STATA = {k: g for k, g in pd.read_csv(_FIX / FILES["Stata"]).groupby("term")}


def _pieces(term):
    ours, ref = PY[term], STATA[term]
    assert ref["reps"].eq(400).all() and len(ref) == 19 and PY["seeds"] == 100
    gap = np.abs(np.asarray(ours["mean"]) - ref["mean"].to_numpy())
    va = np.asarray(ours["sd"]) ** 2 / 100
    vb = ref["sd"].to_numpy() ** 2 / 400
    df = (va + vb) ** 2 / (va**2 / 99 + vb**2 / 399)
    return gap, np.sqrt(va + vb), df


@pytest.mark.parametrize("term", ["ovgap", "unexpgap"])
def test_gap_and_unexplained_part_are_equivalent_to_mmsel(term):
    gap, se, df = _pieces(term)
    upper = (gap + stats.t.ppf(0.95, df) * se) / np.asarray(PY[term]["sampling_se"])
    assert upper.max() < 0.1, np.round(upper, 3)


def test_explained_part_is_within_simulation_error_of_mmsel():
    gap, se, _ = _pieces("expgap")
    assert np.all(gap < 4.5 * se), np.round(gap / se, 2)


def test_the_simulation_converges_to_the_integral_on_that_grid():
    """100 x 50,000 draws against the deterministic integral of the same
    quantile-regression process (``sp.melly_decompose``'s computation)."""
    for term in ("ovgap", "expgap", "unexpgap"):
        ours = PY[term]
        z = np.abs(np.subtract(ours["mean"], ours["limit"]))
        z = z / (np.asarray(ours["sd"]) / 10)
        assert np.all(z < 4.5), (term, np.round(z, 2))


def test_the_default_grid_is_another_target_in_the_tails():
    """The documented difference: at the 5% and 95% quantiles the midpoint
    grid widens the simulated distribution."""
    data = pd.read_csv(_FIX / FILES["data"])
    own = sp.melly_decompose(
        data,
        y="log_wage",
        group="female",
        x=["educ", "exper", "tenure"],
        tau_grid=[0.05, 0.5, 0.95],
    ).quantile_grid
    frozen = np.asarray(PY["ovgap"]["limit_own_grid"])[[0, 9, 18]]
    np.testing.assert_allclose(own["gap"], frozen, rtol=0, atol=1e-9)
    shift = np.subtract(PY["ovgap"]["limit_own_grid"], PY["ovgap"]["limit"])
    shift = np.abs(shift / np.asarray(PY["ovgap"]["sampling_se"]))
    assert shift[[0, 18]].min() > 0.1 > shift[1:18].max()
