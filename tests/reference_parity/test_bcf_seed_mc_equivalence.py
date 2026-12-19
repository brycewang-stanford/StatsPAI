"""Seed-replicated equivalence study: ``sp.bcf`` against R ``bcf``.

A Bayesian causal forest is sampled by MCMC, so two implementations with
different random number generators never return the same number. What can be
tested is whether their answers differ by more than their own Monte Carlo
noise allows, on fixed data, across many chains. This is evidence grade T3
(seed-replication equivalence), not cross-language parity.

Design
------
* Data: ``_fixtures/bart_causal_data.csv`` (n = 300, the DGP of R bcf's help
  page), true propensity supplied to both sides.
* Each side: twenty single-chain fits, 1000 burn-in and 1000 kept draws,
  seeds ``1000 + 100000 k`` for ``k = 9..28``
  (``_fixtures/_generate_bcf_seed_mc_R.R`` with bcf 2.0.2;
  ``_fixtures/_generate_bcf_seed_mc_py.py``, which calls ``sp.bcf(`` with
  ``random_state=`` each seed).
* Margin, fixed before these chains were run: the two seed means of the
  posterior mean ATE differ by less than ``0.15`` posterior standard
  deviations (R's mean posterior SD). The eight-seed screen of
  ``test_bart_causal_seed_screen.py`` (seeds ``k = 1..8``, observed gap 0.06
  posterior SDs) is the development data the margin was chosen on; the
  seeds here are disjoint from it.
* Test: two one-sided tests at 5% with Welch-Satterthwaite degrees of
  freedom.

Also bounded (ratios, not equivalence tests): the mean posterior SD of the
ATE within 10% of R's, and the correlation of the seed-averaged individual
effects at least 0.98.

Not claimed: identity of the samplers. They are independent implementations
of the model of Hahn, Murray and Carvalho (2020); R bcf is GPL and was run
as a black box.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

_FIX = Path(__file__).parent / "_fixtures"
_PY = json.loads((_FIX / "bcf_seed_mc_py.json").read_text(encoding="utf-8"))
_R = json.loads((_FIX / "bcf_seed_mc_R.json").read_text(encoding="utf-8"))

# pre-stated equivalence margin, in posterior standard deviations
DELTA_POSTERIOR_SD = 0.15
SEEDS = [1000 + 100000 * k for k in range(9, 29)]


def _col(side, key):
    return np.array([run[key] for run in side["runs"]], dtype=float)


def test_same_fresh_well_separated_seeds_on_both_sides():
    assert [run["seed"] for run in _PY["runs"]] == SEEDS
    assert [run["seed"] for run in _R["runs"]] == SEEDS
    assert _R["versions"]["bcf"] == "2.0.2"


def test_posterior_mean_ate_is_equivalent_by_tost():
    py, r = _col(_PY, "ate_mean"), _col(_R, "ate_mean")
    delta = DELTA_POSTERIOR_SD * _col(_R, "ate_sd").mean()
    diff = py.mean() - r.mean()
    v_py, v_r = py.var(ddof=1) / py.size, r.var(ddof=1) / r.size
    se = np.sqrt(v_py + v_r)
    dof = (v_py + v_r) ** 2 / (v_py**2 / (py.size - 1) + v_r**2 / (r.size - 1))
    t_crit = stats.t.ppf(0.95, dof)
    # both one-sided nulls (diff <= -delta, diff >= delta) rejected at 5%
    assert diff + t_crit * se < delta
    assert diff - t_crit * se > -delta


def test_posterior_sd_of_the_ate_is_within_ten_percent():
    ratio = _col(_PY, "ate_sd").mean() / _col(_R, "ate_sd").mean()
    assert 0.9 <= ratio <= 1.1


def test_individual_effects_rank_the_same_units():
    py = np.mean([run["cate_mean"] for run in _PY["runs"]], axis=0)
    r = np.mean([run["cate_mean"] for run in _R["runs"]], axis=0)
    assert py.shape == r.shape == (300,)
    assert np.corrcoef(py, r)[0, 1] >= 0.98
