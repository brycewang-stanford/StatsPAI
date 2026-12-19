"""Seed-replicated comparison of the GRF-family forests with ``grf`` (T3).

A forest is a random algorithm: two implementations never grow the same
trees, so a forest cannot be compared with ``grf`` number by number. What
can be compared is the *distribution over seeds* of what each forest
reports on the same data. The fixtures do that
(``_fixtures/_generate_grf_family_seed_mc_{py.py,R.R}``): every forest is
refitted under 50 well-separated seeds (``1000 + 100000 k`` on both sides;
grf forests from consecutive seeds share most of their draws) at its
defaults, on the first 1,000 rows of each design of
``grf_family_stat_data.csv``, against grf 2.6.1.

=============================  ===========================================
forest                         statistic
=============================  ===========================================
``sp.iv_forest`` /             average conditional LATE (doubly robust)
``sp.instrumental_forest``
``sp.multi_arm_forest``        average effect of arms 1 and 2
``sp.lm_forest``               both coefficients at five test points
``sp.regression_forest``       ``E[Y | x]`` at the test points
``sp.multi_regression_forest`` ``E[(Y, Y^2) | x]`` at the test points
``sp.probability_forest``      three class probabilities at the points
``sp.quantile_forest``         quantiles 0.1, 0.5, 0.9 at the points
``sp.survival_forest``         ``S(t | x)``, t = 0.25, 0.5, 1 at the points
=============================  ===========================================

The test points are the origin and plus or minus one on ``x1`` and ``x2``.

**Claim tested.** Equivalence of the seed means within a margin of 0.1
*sampling* standard errors of the statistic, by two one-sided tests at 5%
(for a forest with several statistics, all of them must pass, which keeps
the level at 5%). The margin and the 50 seeds were written into the
generators before any fit was run. The sampling standard error is grf's own
for the average effects; for the test-point predictions, where grf reports
none for several forests, it is the standard deviation of grf's prediction
over 40 independent datasets drawn from the design (``*_sampling_sd``).

**Outcome.**

* Equivalence established (T3): the instrumental forest's average
  conditional LATE (upper bound 0.030 sampling SE), the multi-arm
  forest's two average effects (0.041, 0.039), the regression forest
  (0.072 over five points) and the survival forest (0.088 over fifteen
  point-by-time cells).
* Not established by this first study: the lm forest (0.163), the
  multi-task regression forest (0.125), the probability forest (0.114) and
  the quantile forest (0.229). Their seed means differ from grf's by at most
  0.10, 0.06, 0.05 and 0.06 sampling SD, but a single test-point prediction
  carries Monte Carlo noise of 0.10 to 0.23 sampling SD per fit (up to 0.53
  for a quantile, an order statistic), and 50 seeds leave the bound above
  the margin.

**Second study, for those four** (``_generate_grf_family_seed_mc2_{py.py,
R.R}``). Specified in the generators before any of its fits was run and not
pooled with the first: same data, statistics, margin and sampling SD, 300
new seeds per engine (``900000001 + 100000 k``), reported whichever way it
came out, no seeds added afterwards. All four pass (T3): largest bounds
0.052 (lm), 0.068 (multi-task regression), 0.040 (probability) and 0.089
(quantile); the largest seed-mean gap in any cell is 0.034 sampling SD, and
the lm cell that stood at 0.10 in the first study is at 0.012. The first
study's result for the four is kept below as what it was: a screen.

This is an equivalence grade, not parity: the engines are independent
implementations and no pair of forests agrees tree by tree. Everything
*after* the forest is deterministic and is pinned against grf on grf's own
forest weights in ``test_grf_family_operator_parity.py``; the last tests
below tie each public function to those operators on its own weights.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.forest import _grf_ext as ext

_FIX = pathlib.Path(__file__).parent / "_fixtures"
DELTA_SAMPLING_SE = 0.1
Z_TOST = 1.6448536269514722  # one-sided 5%
EFFECT_STATS = {
    "iv": [("aclate", "aclate_se")],
    "instrumental": [("aclate", "aclate_se")],
    "multiarm": [("ate1", "ate1_se"), ("ate2", "ate2_se")],
}
POINT_KINDS = ("regression", "survival")
# Equivalence not established by the first study at 50 seeds; established by
# the second, powered one at 300 (see the module docstring).
SCREEN_KINDS = ("lm", "multi_regression", "probability", "quantile")
# sp.instrumental_forest is sp.iv_forest under grf's name: one grf series.
R_KEY = {"instrumental": "iv"}


@pytest.fixture(scope="module")
def py():
    path = _FIX / "grf_family_seed_mc_py.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def r():
    path = _FIX / "grf_family_seed_mc_R.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _tost_bound(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Upper end of the 90% interval for |mean_p - mean_q| (axis 0: seeds)."""
    diff = p.mean(axis=0) - q.mean(axis=0)
    se = np.sqrt(p.var(axis=0, ddof=1) / len(p) + q.var(axis=0, ddof=1) / len(q))
    return np.abs(diff) + Z_TOST * se


def _points(rows) -> np.ndarray:
    """(seeds, 5 points, outputs) array of test-point predictions."""
    return np.array([np.reshape(row["points"], (5, -1)) for row in rows], float)


@pytest.mark.parametrize("kind", sorted(EFFECT_STATS))
def test_average_effects_equivalent_within_a_tenth_of_the_sampling_se(py, r, kind):
    theirs = r[R_KEY.get(kind, kind)]
    for stat, se_name in EFFECT_STATS[kind]:
        p = np.array([row[stat] for row in py[kind]])
        q = np.array([row[stat] for row in theirs])
        sampling_se = float(np.mean([row[se_name] for row in theirs]))
        bound = float(_tost_bound(p, q))
        assert bound < DELTA_SAMPLING_SE * sampling_se, (kind, stat, bound)


@pytest.mark.parametrize("kind", sorted(EFFECT_STATS))
def test_reported_standard_errors_agree(py, r, kind):
    """The mean reported standard error of the average effect, a by-product
    of the same fits: within 5% of grf's, the gate of the single-fit screen
    in ``test_grf_family_statistical_parity.py``."""
    theirs = r[R_KEY.get(kind, kind)]
    for _, se_name in EFFECT_STATS[kind]:
        ours = np.mean([row[se_name] for row in py[kind]])
        ref = np.mean([row[se_name] for row in theirs])
        assert ours == pytest.approx(ref, rel=0.05), (kind, se_name)


@pytest.mark.parametrize("kind", POINT_KINDS)
def test_predictions_equivalent_within_a_tenth_of_the_sampling_sd(py, r, kind):
    p, q = _points(py[kind]), _points(r[kind])
    sampling_sd = np.reshape(r[f"{kind}_sampling_sd"], (5, -1)).astype(float)
    ratio = _tost_bound(p, q) / sampling_sd
    assert ratio.max() < DELTA_SAMPLING_SE, (kind, np.round(ratio, 3))


@pytest.fixture(scope="module")
def second():
    """(py, R) fixtures of the second study: 300 new seeds per engine."""
    return tuple(
        json.loads((_FIX / name).read_text(encoding="utf-8"))
        for name in ("grf_family_seed_mc2_py.json", "grf_family_seed_mc2_R.json")
    )


@pytest.mark.parametrize("kind", SCREEN_KINDS)
def test_second_study_equivalent_within_a_tenth_of_the_sampling_sd(second, r, kind):
    """The powered study of the four forests the first one left open. The
    sampling SD is the one the first study froze."""
    p, q = _points(second[0][kind]), _points(second[1][kind])
    assert len(p) == len(q) == 300
    sampling_sd = np.reshape(r[f"{kind}_sampling_sd"], (5, -1)).astype(float)
    ratio = _tost_bound(p, q) / sampling_sd
    assert ratio.max() < DELTA_SAMPLING_SE, (kind, np.round(ratio, 3))


def test_second_study_seeds_are_new_and_spaced(py, r, second):
    for side, first in zip(second, (py, r)):
        for kind in SCREEN_KINDS:
            seeds = [row["seed"] for row in side[kind]]
            assert min(seeds) > 900000000 and min(np.diff(seeds)) >= 100000
            assert not set(seeds) & {row["seed"] for row in first[kind]}


@pytest.mark.parametrize("kind", SCREEN_KINDS)
def test_first_study_screen_seed_means_close(py, r, kind):
    """First study, 50 seeds: a screen, not an equivalence test. The
    threshold was set after the fits (observed differences at most 0.10
    sampling SD)."""
    p, q = _points(py[kind]), _points(r[kind])
    sampling_sd = np.reshape(r[f"{kind}_sampling_sd"], (5, -1)).astype(float)
    gap = np.abs(p.mean(axis=0) - q.mean(axis=0)) / sampling_sd
    assert gap.max() < 0.2, (kind, np.round(gap, 3))


def test_fixtures_use_spaced_seeds(py, r):
    for side in (py, r):
        for kind in (*EFFECT_STATS, *POINT_KINDS, *SCREEN_KINDS):
            seeds = [row["seed"] for row in side[R_KEY.get(kind, kind)]]
            assert len(seeds) == 50 and min(np.diff(seeds)) >= 100000


# --------------------------------------------------------------------------- #
#  Each public function is the grf-pinned operator on its own forest weights
# --------------------------------------------------------------------------- #

N = 300
KW = dict(n_estimators=100, random_state=3)
# Weighted sums over 300 rows of numbers of order one.
ATOL = 1e-11


@pytest.fixture(scope="module")
def designs():
    df = pd.read_csv(_FIX / "grf_family_stat_data.csv")
    return {k: d.iloc[:N] for k, d in df.groupby("design")}


def _X(d: pd.DataFrame) -> np.ndarray:
    return d[[f"x{j}" for j in range(1, 6)]].to_numpy()


def _means(weights, columns) -> np.ndarray:
    return ext.weighted_solve(
        ext.KIND_MULTI_REG,
        weights,
        columns,
        np.ones(len(columns)),
        np.array([float(columns.shape[1])]),
    )


def test_regression_forests_are_weighted_means(designs):
    d = designs["quantile"]
    y = d.Y.to_numpy()
    fit = sp.regression_forest(y=y, covariates=_X(d), **KW)
    own = _means(fit.forest_weights(), y[:, None])[:, 0]
    np.testing.assert_allclose(fit.predictions, own, rtol=0, atol=ATOL)

    both = np.column_stack([y, y**2])
    fit = sp.multi_regression_forest(y=both, covariates=_X(d), **KW)
    own = _means(fit.forest_weights(), both)
    np.testing.assert_allclose(fit.predictions, own, rtol=0, atol=ATOL)


def test_probability_forest_is_weighted_class_frequencies(designs):
    d = designs["multiarm"]
    cls = d.W.to_numpy().astype(int)
    fit = sp.probability_forest(y=cls, covariates=_X(d), **KW)
    own = _means(fit.forest_weights(), np.eye(3)[cls])
    np.testing.assert_allclose(fit.predictions, own, rtol=0, atol=ATOL)
    np.testing.assert_allclose(fit.predictions.sum(axis=1), 1.0, rtol=0, atol=ATOL)


def test_quantile_forest_is_weighted_quantiles(designs):
    d = designs["quantile"]
    y = d.Y.to_numpy()
    qs = np.array([0.1, 0.5, 0.9])
    fit = sp.quantile_forest(y=y, covariates=_X(d), quantiles=qs, **KW)
    own = ext.quantiles_from_weights(fit.forest_weights(), y, qs)
    # Order statistics of y: the same floating-point numbers.
    np.testing.assert_array_equal(fit.predictions, own)


def test_survival_forest_is_weighted_kaplan_meier(designs):
    d = designs["survival"]
    fit = sp.survival_forest(time=d.Y, event=d.D, covariates=_X(d), **KW)
    grid = fit.failure_times
    tidx = np.searchsorted(grid, d.Y.to_numpy(), side="right")
    own = ext.km_from_weights(
        fit.forest_weights(),
        tidx,
        d.D.to_numpy().astype(float),
        np.ones(N),
        grid.size,
        nelson_aalen=False,
    )
    np.testing.assert_allclose(fit.predictions, own, rtol=0, atol=ATOL)


def test_lm_and_multi_arm_forests_are_local_least_squares(designs):
    d = designs["lm"]
    R = d[["W", "W2"]].to_numpy()
    y_hat = np.full(N, d.Y.mean())
    w_hat = np.tile(R.mean(axis=0), (N, 1))
    fit = sp.lm_forest(
        y=d.Y, regressors=R, covariates=_X(d), Y_hat=y_hat, W_hat=w_hat, **KW
    )
    M = np.column_stack([d.Y - y_hat, R - w_hat])
    own = ext.weighted_solve(
        ext.KIND_MULTI_CAUSAL, fit.forest_weights(), M, np.ones(N), np.array([1.0, 2.0])
    )
    np.testing.assert_allclose(fit.coefficients[:, :, 0], own, rtol=0, atol=ATOL)

    d = designs["multiarm"]
    arms = np.eye(3)[d.W.to_numpy().astype(int)]
    y_hat = np.full(N, d.Y.mean())
    w_hat = np.tile(arms.mean(axis=0), (N, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit = sp.multi_arm_forest(
            y=d.Y, treat=d.W, covariates=_X(d), Y_hat=y_hat, W_hat=w_hat, **KW
        )
    M = np.column_stack([d.Y - y_hat, arms[:, 1:] - w_hat[:, 1:]])
    own = ext.weighted_solve(
        ext.KIND_MULTI_CAUSAL, fit.forest_weights(), M, np.ones(N), np.array([1.0, 2.0])
    )
    np.testing.assert_allclose(fit.cate[1], own[:, 0], rtol=0, atol=ATOL)
    np.testing.assert_allclose(fit.cate[2], own[:, 1], rtol=0, atol=ATOL)


@pytest.mark.parametrize("name", ["iv_forest", "instrumental_forest"])
def test_instrumental_forest_is_the_local_wald_solve(designs, name):
    d = designs["iv"]
    y_hat = np.full(N, d.Y.mean())
    w_hat = np.full(N, d.W.mean())
    z_hat = np.full(N, d.Z.mean())
    args = dict(y=d.Y, treat=d.W, instrument=d.Z, covariates=_X(d))
    nuis = dict(Y_hat=y_hat, W_hat=w_hat, Z_hat=z_hat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if name == "iv_forest":
            fit = sp.iv_forest(**args, **nuis, **KW)
        else:
            fit = sp.instrumental_forest(**args, **nuis, **KW)
    M = np.column_stack([d.Y - y_hat, d.W - w_hat, d.Z - z_hat])
    own = ext.weighted_solve(
        ext.KIND_INSTRUMENTAL, fit.forest_weights(), M, np.ones(N), np.zeros(1)
    )[:, 0]
    np.testing.assert_allclose(fit.cate, own, rtol=0, atol=ATOL)
