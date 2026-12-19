"""Reference parity: sp.a_learning, sp.snmm and sp.q_learning against R.

Fixture ``_fixtures/dtr_backward_R.json`` is written by
``_fixtures/_generate_dtr_backward_R.R`` (R 4.5.2, DTRreg 2.4, DynTxRegime
4.16; versions inside the fixture) from ``_fixtures/dtr_backward.csv``
(``_generate_dtr_backward_data.py``), which this test reads as the same bytes.

What is compared
----------------
* ``sp.a_learning`` vs ``DTRreg::DTRreg(method="gest", weight="none",
  dtr=TRUE)``: blip parameters, each row's recommended action and the mean
  outcome under the estimated regime. With two stages everything agrees as
  it stands. With three, DTRreg carries the outcome back by a different rule
  (see the three-stage test), which is pinned by running StatsPAI under it.
* ``sp.snmm`` vs the same call with ``dtr=FALSE`` (the blip-to-zero outcome
  is carried back, not the optimal-regime one): blip parameters, and the
  mean blipped-down outcome, which equals DTRreg's stage-1 treatment-free
  intercept.
* ``sp.q_learning`` vs ``DynTxRegime::qLearn`` with linear main-effect and
  contrast models on the same history: the value, each row's recommended
  action, the share treated and the norm of the fitted advantage.

Conventions the numbers depend on
---------------------------------
StatsPAI solves ``sum (A - pi) H (Y - A H'psi) = 0`` with no treatment-free
model. DTRreg always fits at least an intercept; with a logistic treatment
model on the same history ``H`` its score equation gives ``sum (A - pi) H =
0``, so the intercept drops out of the blip equation and the two solve the
same system. This holds only while the propensity bounds (0.05, 0.95) do not
bind, which the fixture's fitted range confirms. Neither side reports a
standard error for these calls, so none is compared.

Tolerance: 1e-6 relative. Both sides are closed-form linear solves after a
logistic maximum-likelihood fit; StatsPAI adds ``1e-6 I`` to the (unscaled)
moment matrix, which moves psi by about 3e-8 relative (observed maximum
1e-7). Q-learning is ordinary least squares on both sides (observed 1e-13,
gate 1e-9).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_REF = json.loads((_FIX / "dtr_backward_R.json").read_text(encoding="utf-8"))
_DF = pd.read_csv(_FIX / "dtr_backward.csv", float_precision="round_trip")

_CONFIGS = {
    "k3_baseline": dict(
        actions=["a1", "a2", "a3"],
        stage_covariates=[["x1"], ["x2"], ["x3"]],
        baseline=["b0"],
    ),
    "k2_nobaseline": dict(
        actions=["a1", "a2"], stage_covariates=[["x1"], ["x2"]], baseline=None
    ),
}

# the 1e-6 ridge on the moment matrix; see the module docstring
_GEST_RTOL = 1e-6
# ordinary least squares on identical doubles
_OLS_RTOL = 1e-9


def test_fixture_versions():
    meta = _REF["meta"]
    assert meta["DTRreg"] == "2.4"
    assert meta["DynTxRegime"] == "4.16"
    assert meta["n"] == len(_DF) == 600


@pytest.mark.parametrize("name", sorted(_CONFIGS))
def test_propensity_bounds_do_not_bind(name):
    # the equivalence with DTRreg's intercept-only treatment-free model
    # needs unclipped maximum-likelihood propensities
    for key in ("a_learning", "snmm"):
        for lo, hi in _REF[name][key]["propensity_range"]:
            assert 0.05 < lo and hi < 0.95


def _history(cfg, k, frame):
    cols = list(cfg["baseline"] or [])
    for j in range(k):
        cols += [cfg["actions"][j]] + cfg["stage_covariates"][j]
    cols += cfg["stage_covariates"][k]
    return np.column_stack([np.ones(len(frame)), frame[cols].to_numpy(float)]), cols


def test_a_learning_matches_dtrreg_gest_two_stages():
    cfg = _CONFIGS["k2_nobaseline"]
    ref = _REF["k2_nobaseline"]["a_learning"]
    res = sp.a_learning(_DF, y="y", **cfg)
    for ours, theirs in zip(res.psi, ref["psi"]):
        np.testing.assert_allclose(ours, theirs, rtol=_GEST_RTOL)
    np.testing.assert_array_equal(res.optimal_actions[:, 0], ref["opt_treat"][0])
    assert res.value == pytest.approx(ref["value"], rel=_GEST_RTOL)


def test_a_learning_three_stages_and_dtrreg_carry_back_convention():
    """Stages 3 and 2 agree as they stand; stage 1 agrees under DTRreg's rule.

    Carrying the outcome back past two later stages, StatsPAI adds each later
    stage's regret at the observed history (Murphy 2003, Robins 2004). DTRreg
    2.4 decides the stage-3 recommendation with ``a2`` replaced by its
    recommended value (covariates as observed) and multiplies by the contrast
    at the observed history; 8 of the 600 pseudo-outcomes differ, and the
    stage-1 parameters by up to 0.8%. The convention is pinned by building
    DTRreg's pseudo-outcome from StatsPAI's own stage-3 and stage-2 estimates
    and solving stage 1 with ``sp.a_learning``.
    """
    cfg = _CONFIGS["k3_baseline"]
    ref = _REF["k3_baseline"]["a_learning"]
    res = sp.a_learning(_DF, y="y", **cfg)
    for k in (2, 1):
        np.testing.assert_allclose(res.psi[k], ref["psi"][k], rtol=_GEST_RTOL)

    a2, a3 = _DF["a2"].to_numpy(float), _DF["a3"].to_numpy(float)
    h2, _ = _history(cfg, 1, _DF)
    h3, _ = _history(cfg, 2, _DF)
    c2, c3 = h2 @ res.psi[1], h3 @ res.psi[2]
    best2 = (c2 > 0).astype(float)
    np.testing.assert_array_equal(best2, res.optimal_actions[:, 1])
    h3_cf, _ = _history(cfg, 2, _DF.assign(a2=best2))
    best3_cf = (h3_cf @ res.psi[2] > 0).astype(float)
    carried = _DF["y"].to_numpy() + (best3_cf - a3) * c3 + (best2 - a2) * c2
    stage1 = sp.a_learning(
        _DF.assign(y_carried=carried),
        y="y_carried",
        actions=["a1"],
        stage_covariates=[["x1"]],
        baseline=["b0"],
    )
    np.testing.assert_allclose(stage1.psi[0], ref["psi"][0], rtol=_GEST_RTOL)
    np.testing.assert_array_equal(stage1.optimal_actions[:, 0], ref["opt_treat"][0])
    assert stage1.value == pytest.approx(ref["value"], rel=_GEST_RTOL)
    # DTRreg's reported later-stage recommendations follow the same rule:
    # earlier actions at their recommended values
    best1 = stage1.optimal_actions[:, 0].astype(float)
    h2_cf, _ = _history(cfg, 1, _DF.assign(a1=best1))
    best2_cf = (h2_cf @ res.psi[1] > 0).astype(float)
    np.testing.assert_array_equal(best2_cf, ref["opt_treat"][1])
    h3_cf2, _ = _history(cfg, 2, _DF.assign(a1=best1, a2=best2_cf))
    np.testing.assert_array_equal(
        (h3_cf2 @ res.psi[2] > 0).astype(float), ref["opt_treat"][2]
    )


@pytest.mark.parametrize("name", sorted(_CONFIGS))
def test_snmm_matches_dtrreg_static_effect(name):
    ref = _REF[name]["snmm"]
    res = sp.snmm(_DF, y="y", **_CONFIGS[name])
    assert len(res.blip_params) == len(ref["psi"])
    for ours, theirs in zip(res.blip_params, ref["psi"]):
        np.testing.assert_allclose(ours, theirs, rtol=_GEST_RTOL)
    # the mean of the outcome with every stage's blip removed is the
    # intercept of DTRreg's stage-1 treatment-free model
    assert res.value == pytest.approx(
        ref["treatment_free_intercept"][0], rel=_GEST_RTOL
    )


@pytest.mark.parametrize("name", sorted(_CONFIGS))
def test_q_learning_matches_dyntxregime(name):
    ref = _REF[name]["q_learning"]
    res = sp.q_learning(_DF, y="y", **_CONFIGS[name])
    assert res.value == pytest.approx(ref["value"], rel=_OLS_RTOL)
    for k, stage in enumerate(ref["stages"]):
        advantage = np.asarray(stage["advantage"])
        # no row sits on the decision boundary, so the rule is unambiguous
        assert np.min(np.abs(advantage)) > 1e-6
        np.testing.assert_array_equal(res.optimal_actions[:, k], stage["opt_treat"])
        ours = res.stage_coefs[k]
        assert ours["advantage_norm"] == pytest.approx(
            float(np.linalg.norm(advantage)), rel=_OLS_RTOL
        )
        assert ours["fraction_treat_optimal"] == pytest.approx(
            float(np.mean(stage["opt_treat"])), rel=1e-12
        )
