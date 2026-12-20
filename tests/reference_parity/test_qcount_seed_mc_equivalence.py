"""``sp.qcount`` against Stata ``qcount`` (SSC) and R ``Qtools::rq.counts``
(evidence grade T3).

The estimator averages quantile regressions of the jittered count over many
draws of uniform noise (Machado and Santos Silva 2005). The three programs
compute the same average with their own noise, so their numbers can agree
only up to simulation error, and the error shrinks with replication.

**Plan, written before any of the three sides was run.**

* Data: ``b7_count_data.csv`` (600 rows, 41% zeros), ``y ~ x1 + x2``, at the
  quantiles 0.25, 0.5, 0.75 and 0.9. At 0.25, below the share of zeros, the
  slopes rest on the floor 1e-5 that replaces non-positive values before
  the logarithm; it is the same on all sides.
* 30 independent fits per side and quantile, each averaging 200 jittered
  samples: seeds ``1000 + 100000 k`` for StatsPAI and R. Stata's ``qcount``
  resets its own generator (two pilot runs under different ``set seed``
  gave the same numbers to the last digit), so its replications use the
  data in a random row order drawn from those seeds, which hands every row
  new noise.
* Margins: 0.1 of the reported standard error for each coefficient, 5% for
  each standard error. A pilot fit moves by 0.04 standard errors from seed
  to seed, so 30 fits leave a half-width below 0.02.
* Two one-sided Welch tests at 5%; every coefficient at every quantile has
  to pass, against each reference separately.

**Outcome.** Equivalent to ``Qtools`` in every cell. Against Stata 11 of the
12 coefficients passed; the slope of ``x1`` at the 0.25 quantile did not
(upper bound 0.110, margin 0.1). The Stata side of the plan was flawed: the
generator is reset to the same state in every call, so each replication
uses the same set of uniform draws and the row order only changes which row
gets which. The thirty replications are not independent and their spread
understates the error of their mean.

**Second study against Stata, written after the first and before it was
run.** One long Stata run per quantile, ``rep(12000)`` in the original row
order, which is 12,000 independent jittered samples, against 150 new StatsPAI
fits of 200 (seeds ``1000 + 100000 k``, k = 31..180). The simulation error of
the Stata run is the standard deviation of the StatsPAI fits times
``sqrt(200 / 12000)``. Same margins and cells, two one-sided normal tests at
5%. (Two runs with ``rep(6000)`` at the 0.25 and 0.5 quantiles had been made
to find the flaw; Stata's fixed stream means their draws are part of the
long run.)

**Outcome of the second study.** Equivalent in every cell. A small
systematic gap is left at the median (0.028 standard errors for ``x2``). Its
cause is not noise: ``x2`` is binary with an even number of rows in each
group, so the median regression of most jittered samples has a whole segment
of solutions, and StatsPAI, ``quantreg`` and Stata's ``qreg`` each report
another point of it. The replay below shows it on identical noise: at 0.25,
0.75 and 0.9 the coefficients equal ``quantreg``'s to 1e-12, at 0.5 the loss
does, and so does the one coefficient that is unique. The reported standard
error also falls slightly with the number of draws (by 0.3% to 0.6% from 200
to 12,000 at 0.25), as its formula says.

``test_count_models_b7_parity.py`` keeps the older single-run screen.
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
    "py": "qcount_seed_mc_py.json",
    "R": "qcount_seed_mc_R.json",
    "Stata": "qcount_seed_mc_Stata.csv",
    "data": "b7_count_data.csv",
    "py_2": "qcount_seed_mc2_py.json",
    "Stata_2": "qcount_seed_mc2_Stata.csv",
    "jitter": "qcount_jitter_draws.csv",
    "jitter_R": "qcount_jitter_R.json",
}
COLUMNS = ["b_cons", "b_x1", "b_x2", "se_cons", "se_x1", "se_x2"]
QUANTILES = (25, 50, 75, 90)
K = 30
MARGIN_SE, MARGIN_RATIO = 0.1, 0.05


def _load():
    out = {}
    for side in ("py", "R"):
        raw = json.loads((_FIX / FILES[side]).read_text(encoding="utf-8"))
        out[side] = {q: np.asarray(raw[f"q{q}"], dtype=float) for q in QUANTILES}
    table = pd.read_csv(_FIX / FILES["Stata"])
    out["Stata"] = {
        q: table.loc[table["q"] == q, COLUMNS].to_numpy() for q in QUANTILES
    }
    return out


RUNS = _load()


def _upper(a, b):
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


def _bounds(ours, ref):
    """Upper ends in reported standard errors, and in log points for them."""
    b = _upper(ours[:, :3], ref[:, :3]) / ref[:, 3:].mean(axis=0)
    return b, _upper(np.log(ours[:, 3:]), np.log(ref[:, 3:]))


@pytest.mark.parametrize("q", QUANTILES)
def test_seed_means_are_equivalent_to_qtools(q):
    ours, ref = RUNS["py"][q], RUNS["R"][q]
    assert ours.shape == ref.shape == (K, 6)
    # every replication drew new noise
    assert len(np.unique(ref[:, 1])) == len(np.unique(ours[:, 1])) == K
    b_upper, se_upper = _bounds(ours, ref)
    assert b_upper.max() < MARGIN_SE, np.round(b_upper, 4)
    assert se_upper.max() < np.log1p(MARGIN_RATIO), np.round(se_upper, 4)


def test_first_stata_study_missed_one_cell():
    """Recorded outcome: one of twelve coefficients outside the margin."""
    bounds = {q: _bounds(RUNS["py"][q], RUNS["Stata"][q]) for q in QUANTILES}
    missed = [
        (q, int(j)) for q in QUANTILES for j in np.flatnonzero(bounds[q][0] >= 0.1)
    ]
    assert missed == [(25, 1)] and bounds[25][0][1] < 0.12
    assert max(se.max() for _, se in bounds.values()) < np.log1p(MARGIN_RATIO)


@pytest.mark.parametrize("q", QUANTILES)
def test_second_study_is_equivalent_to_stata(q):
    raw = json.loads((_FIX / FILES["py_2"]).read_text(encoding="utf-8"))
    ours = np.asarray(raw[f"q{q}"], dtype=float)
    table = pd.read_csv(_FIX / FILES["Stata_2"])
    row = table[table["q"] == q]
    assert ours.shape == (150, 6) and row["reps"].tolist() == [12000]
    ref = row[COLUMNS].to_numpy()[0]
    ours[:, 3:], ref[3:] = np.log(ours[:, 3:]), np.log(ref[3:])
    mc = ours.std(axis=0, ddof=1) * np.sqrt(1 / 150 + 200 / 12000)
    upper = np.abs(ours.mean(axis=0) - ref) + stats.norm.ppf(0.95) * mc
    b_upper = upper[:3] / np.exp(ref[3:])
    assert b_upper.max() < MARGIN_SE, np.round(b_upper, 4)
    assert upper[3:].max() < np.log1p(MARGIN_RATIO), np.round(upper[3:], 4)


@pytest.mark.parametrize("q", QUANTILES)
def test_one_jittered_sample_equals_quantreg_on_the_same_noise(q):
    data = pd.read_csv(_FIX / FILES["data"])
    noise = np.loadtxt(_FIX / FILES["jitter"], delimiter=",")
    raw = json.loads((_FIX / FILES["jitter_R"]).read_text(encoding="utf-8"))
    ref, tau = np.asarray(raw[f"q{q}"]), q / 100
    X = np.column_stack([np.ones(len(data)), data["x1"], data["x2"]])

    def loss(b, w):
        u = w - X @ b
        return float(np.sum(u * (tau - (u < 0))))

    for j in range(20):
        u = np.random.default_rng(j + 1).random(len(data))
        np.testing.assert_array_equal(u, noise[:, j])
        fit = sp.qcount("y ~ x1 + x2", data=data, quantile=tau, reps=1, seed=j + 1)
        b = fit.params[["Intercept", "x1", "x2"]].to_numpy()
        w = np.log(np.maximum(data["y"].to_numpy() + u - tau, 1e-5))
        assert loss(b, w) == pytest.approx(loss(ref[j], w), rel=1e-12)
        if q == 50:
            assert b[1] == pytest.approx(ref[j, 1], rel=1e-12)
        else:
            np.testing.assert_allclose(b, ref[j], rtol=1e-12)


@pytest.mark.parametrize("q", [50, 90])
def test_one_live_fit_belongs_to_the_seed_distribution(q):
    data = pd.read_csv(_FIX / FILES["data"])
    fit = sp.qcount("y ~ x1 + x2", data=data, quantile=q / 100, reps=200, seed=77)
    ref = RUNS["Stata"][q]
    names = ["Intercept", "x1", "x2"]
    gap = np.abs(fit.params[names].to_numpy() - ref[:, :3].mean(axis=0))
    assert np.all(gap < 4.5 * ref[:, :3].std(axis=0, ddof=1))
    # the simulation error the fit reports is the spread between seeds; the
    # SD of 30 runs is itself known to 13%, hence a factor of 1.6
    ratio = fit.model_info["jitter_se"][names] / ref[:, :3].std(axis=0, ddof=1)
    assert np.all((ratio > 1 / 1.6) & (ratio < 1.6))
