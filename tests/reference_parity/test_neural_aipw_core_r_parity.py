"""The deterministic last step of ``sp.dragonnet`` and ``sp.gnn_causal``.

Neither estimator has an R or Stata implementation: the nuisance functions
come from a neural network (DragonNet) or from a random forest on
graph-propagated features (``gnn_causal``), and a different library would
train a different model. What can be held against a reference is
everything that happens once the nuisances exist, and, for ``gnn_causal``,
the feature propagation that happens before they are fitted.

``_fixtures/neural_aipw_core_data.csv`` holds two data sets together with
the outcome predictions and propensities one training run of each
estimator produced (``_generate_neural_aipw_core_data.py``).
``_generate_neural_aipw_core_R.R`` hands exactly those numbers to
``drtmle`` (``Qn=``, ``gn=``, ``tolg = 0``), whose AIPTW estimate of
``E[Y(1)] - E[Y(0)]``, standard error, Wald interval and p-value are in
``neural_aipw_core_R.json``, and builds the propagated features
``[X, WX, W^2 X]`` with ``spdep`` (row-standardised weights, isolates get
a zero lag).

Three links, each an equality:

1. ``statspai.neural_causal._scores`` (the code both estimators call) on
   the frozen nuisances equals ``drtmle``: 1e-12 relative on the estimate
   and the standard error (observed 2e-15; both sides are a mean and a
   standard deviation of the same 400 or 150 scores, so only the
   summation order differs). The Wald interval and p-value of
   ``models._inference`` equal ``drtmle``'s ``ci`` and ``wald_test``.
2. ``sp.gnn_causal(...)``'s ``feature_map`` equals ``spdep``'s lags at
   1e-12, and its reported ATE / SE / CI / p-value are the shared step
   applied to the nuisances it reports.
3. ``sp.dragonnet(...)``'s reported ATE / SE / CI / p-value are the shared
   step applied to the nuisances it reports (needs ``torch``).

What this does not cover: the trained network and the forest themselves.
Those are random and library-specific; known-truth recovery tests in
``test_oct2026_third_pass.py`` and ``test_oct2026_fifth_pass.py`` stand in.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.neural_causal._scores import aipw_ate, aipw_scores
from statspai.neural_causal.models import _inference

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "neural_aipw_core_R.json").read_text(encoding="utf-8"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # pandas 4 deprecates the argument
    DATA = pd.read_csv(FX / "neural_aipw_core_data.csv", float_precision="round_trip")
EDGES = pd.read_csv(FX / "neural_aipw_core_edges.csv")

CORE_TOL = 1e-12


def _block(name: str) -> pd.DataFrame:
    return DATA[DATA.block == name].drop(columns="block").reset_index(drop=True)


def _core(frame: pd.DataFrame):
    scores = aipw_scores(
        frame["y"].to_numpy(),
        frame["d"].to_numpy(),
        frame["mu0"].to_numpy(),
        frame["mu1"].to_numpy(),
        frame["e"].to_numpy(),
    )
    return aipw_ate(scores)


def _adjacency(n: int) -> np.ndarray:
    A = np.zeros((n, n))
    i, j = EDGES["i"].to_numpy() - 1, EDGES["j"].to_numpy() - 1
    A[i, j] = 1.0
    A[j, i] = 1.0
    return A


# ---------------------------------------------------------------------------
# 1. the shared AIPW step against drtmle, on frozen nuisances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["dragonnet", "gnn"])
def test_aipw_step_equals_drtmle_on_the_same_nuisances(name):
    ref = REF["aiptw"][name]
    ate, se = _core(_block(name))
    assert ate == pytest.approx(ref["ate"], rel=CORE_TOL)
    assert ate == pytest.approx(ref["ey1"] - ref["ey0"], rel=CORE_TOL)
    assert se == pytest.approx(ref["se"], rel=CORE_TOL)


@pytest.mark.parametrize("name", ["dragonnet", "gnn"])
def test_wald_interval_and_p_value_equal_drtmle(name):
    ref = REF["aiptw"][name]
    ate, se = _core(_block(name))
    pvalue, (low, high) = _inference(ate, se, 0.05)
    # same estimate, same standard error, the normal quantile at 0.975
    assert low == pytest.approx(ref["ci_low"], rel=1e-10)
    assert high == pytest.approx(ref["ci_high"], rel=1e-10)
    assert ate / se == pytest.approx(ref["z"], rel=1e-10)
    # a tail probability of order 1e-38 (dragonnet block): relative accuracy
    # is that of the two normal-tail routines, not of the estimate
    assert pvalue == pytest.approx(ref["p"], rel=1e-8)


def test_the_dragonnet_block_has_clipped_propensities():
    """The frozen propensities include the estimator's clip at 0.01 / 0.99,
    so the comparison covers scores with weight 100."""
    e = _block("dragonnet")["e"]
    assert e.min() >= 0.01 and e.max() <= 0.99
    assert ((e <= 0.01 + 1e-9) | (e >= 0.99 - 1e-9)).sum() >= 10


# ---------------------------------------------------------------------------
# 2. sp.gnn_causal: propagated features against spdep, then the shared step
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gnn_fit():
    frame = _block("gnn")
    return frame, sp.gnn_causal(
        frame[["y", "d", "x1", "x2"]],
        y="y",
        treat="d",
        covariates=["x1", "x2"],
        adjacency=_adjacency(len(frame)),
        n_trees=100,
        random_state=3,
    )


def test_gnn_causal_feature_map_equals_spdep_lags(gnn_fit):
    _, res = gnn_fit
    ref = np.asarray(REF["gnn_features"], dtype=float)
    assert res.feature_map.shape == ref.shape == (150, 6)
    np.testing.assert_allclose(res.feature_map, ref, rtol=1e-12, atol=1e-14)
    # units without neighbours: zero lags on both sides
    isolates = np.asarray(REF["gnn_isolates"]) - 1
    assert {0, 1} <= set(isolates.tolist())
    assert not res.feature_map[isolates, 2:].any()


def test_gnn_causal_reports_the_shared_step_of_its_own_nuisances(gnn_fit):
    frame, res = gnn_fit
    detail = res.detail
    scores = aipw_scores(
        frame["y"].to_numpy(),
        frame["d"].to_numpy(),
        detail["mu0"],
        detail["mu1"],
        detail["propensity"],
    )
    ate, se = aipw_ate(scores)
    assert res.ate == ate and res.se == se
    np.testing.assert_array_equal(detail["aipw_scores"], scores)
    crit = stats.norm.ppf(0.975)
    assert res.ci == pytest.approx((ate - crit * se, ate + crit * se), rel=1e-13)
    assert res.pvalue == pytest.approx(2 * stats.norm.sf(abs(ate / se)), rel=1e-13)
    assert detail["propensity"].min() >= 0.02 and detail["propensity"].max() <= 0.98


# ---------------------------------------------------------------------------
# 3. sp.dragonnet: the shared step of its own nuisances
# ---------------------------------------------------------------------------


def test_dragonnet_reports_the_shared_step_of_its_own_nuisances():
    pytest.importorskip("torch")
    frame = _block("dragonnet")
    res = sp.dragonnet(
        frame[["y", "d", "x1", "x2"]],
        y="y",
        treat="d",
        covariates=["x1", "x2"],
        epochs=15,
        random_state=7,
    )
    info = res.model_info
    scores = aipw_scores(
        frame["y"].to_numpy(),
        frame["d"].to_numpy(),
        info["mu0"],
        info["mu1"],
        info["propensity"],
    )
    ate, se = aipw_ate(scores)
    assert res.estimate == ate and res.se == se
    assert info["ate_aipw"] == ate
    np.testing.assert_array_equal(info["aipw_scores"], scores)
    pvalue, ci = _inference(ate, se, 0.05)
    assert res.pvalue == pvalue and tuple(res.ci) == ci
    assert info["propensity"].min() >= 0.01 and info["propensity"].max() <= 0.99
