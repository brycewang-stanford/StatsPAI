"""Seed-replicated equivalence study: ``sp.rate_split`` against grf.

``sp.rate_split`` fits a causal forest on one half of the sample, ranks the
other half by its predictions and evaluates the rank-weighted average
treatment effect (RATE) on the held-out half's doubly-robust scores: grf's
train / evaluate recipe (``causal_forest`` on each half,
``rank_average_treatment_effect(eval.forest, priorities)``). The RATE
operator itself is pinned to grf at 1e-10 given the same forest outputs
(``test_ml_causal_R_parity.py``); what is left is two forests, which are
random. Here the data and the split are held fixed and the forests are
regrown under 100 well-separated seeds on each side. Evidence grade T3
(seed-replication equivalence), not cross-language parity.

Design
------
* Data: ``_fixtures/ml_causal_cate.csv`` (n = 1000). Split:
  ``_fixtures/rate_split_seed_mc_split.csv``, the halves
  ``sp.rate_split(..., n_splits=1, random_state=7)`` draws (the Python
  generator asserts this), read by the R side.
* Each side: forests of 2000 trees (the default of both), seeds
  ``1000 + 100000 k``, ``k = 1..100``
  (``_fixtures/_generate_rate_split_seed_mc_py.py`` calls
  ``sp.rate_split(``; ``_generate_rate_split_seed_mc_R.R`` uses grf 2.6.1).
* Margin, fixed before the runs: the seed means of AUTOC and of QINI differ
  by less than ``0.1`` sampling standard errors (grf's mean reported
  standard error), the margin of ``test_grf_seed_mc_equivalence.py``.
* Test: two one-sided tests at 5% with Welch-Satterthwaite degrees of
  freedom.

The standard errors are different estimators (StatsPAI: rank-corrected
influence function; grf: half-sample bootstrap, 200 draws); their seed means
are bounded within 10% of each other, a ratio and not an equivalence test.

Not covered: the default ``n_splits=21`` median aggregation, which has no
grf counterpart, and forests with fixed effects.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

_FIX = Path(__file__).parent / "_fixtures"
_PY = json.loads((_FIX / "rate_split_seed_mc_py.json").read_text(encoding="utf-8"))
_R = json.loads((_FIX / "rate_split_seed_mc_R.json").read_text(encoding="utf-8"))

# pre-stated equivalence margin, in sampling standard errors
DELTA_SAMPLING_SE = 0.1
SEEDS = [1000 + 100000 * k for k in range(1, 101)]


def _col(side, target, key):
    return np.array([run[target][key] for run in side["runs"]], dtype=float)


def test_same_well_separated_seeds_and_trees_on_both_sides():
    assert [run["seed"] for run in _PY["runs"]] == SEEDS
    assert [run["seed"] for run in _R["runs"]] == SEEDS
    assert _PY["num_trees"] == _R["num_trees"] == 2000
    assert _R["versions"]["grf"] == "2.6.1"


@pytest.mark.parametrize("target", ["AUTOC", "QINI"])
def test_seed_means_are_equivalent_by_tost(target):
    py, r = _col(_PY, target, "estimate"), _col(_R, target, "estimate")
    delta = DELTA_SAMPLING_SE * _col(_R, target, "se").mean()
    diff = py.mean() - r.mean()
    v_py, v_r = py.var(ddof=1) / py.size, r.var(ddof=1) / r.size
    se = np.sqrt(v_py + v_r)
    dof = (v_py + v_r) ** 2 / (v_py**2 / (py.size - 1) + v_r**2 / (r.size - 1))
    t_crit = stats.t.ppf(0.95, dof)
    assert diff + t_crit * se < delta
    assert diff - t_crit * se > -delta


@pytest.mark.parametrize("target", ["AUTOC", "QINI"])
def test_standard_errors_are_within_ten_percent(target):
    ratio = _col(_PY, target, "se").mean() / _col(_R, target, "se").mean()
    assert 0.9 <= ratio <= 1.1
