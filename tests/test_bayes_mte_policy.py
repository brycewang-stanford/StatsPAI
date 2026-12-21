"""Tests for BayesianMTEResult.policy_effect + policy-weight builders."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.bayes import (
    bayes_mte,
    policy_weight_ate,
    policy_weight_marginal,
    policy_weight_prte,
    policy_weight_subsidy,
)

pymc = pytest.importorskip(
    "pymc",
    reason="PyMC is an optional dependency; skip Bayesian tests if missing.",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _mte_dgp(n, mte_fn, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=n)
    U = rng.normal(size=n)
    linpred = 0.8 * Z + U
    D = (linpred > 0).astype(float)
    u_obs = 1 / (1 + np.exp(-linpred))
    tau = np.array([mte_fn(u) for u in u_obs])
    Y = 1.0 + tau * D + 0.3 * rng.normal(size=n)
    return pd.DataFrame({"y": Y, "d": D, "z": Z})


@pytest.fixture
def decreasing_mte_data():
    """MTE(u) = 2 - 2*u — decreasing selection on gains."""
    return _mte_dgp(500, mte_fn=lambda u: 2.0 - 2.0 * u, seed=701)


@pytest.fixture
def mte_result(decreasing_mte_data):
    return bayes_mte(
        decreasing_mte_data,
        y="y",
        treat="d",
        instrument="z",
        poly_u=2,
        draws=400,
        tune=400,
        chains=2,
        progressbar=False,
        random_state=42,
    )


# ---------------------------------------------------------------------------
# Weight builders: input validation
# ---------------------------------------------------------------------------


def test_policy_weight_ate_is_uniform():
    w = policy_weight_ate()(np.linspace(0, 1, 11))
    np.testing.assert_allclose(w, np.ones(11))


@pytest.mark.parametrize(
    "u_lo, u_hi",
    [
        (-0.1, 0.5),
        (0.0, 1.5),
        (0.7, 0.3),
        (0.5, 0.5),
    ],
)
def test_policy_weight_subsidy_rejects_invalid_bounds(u_lo, u_hi):
    with pytest.raises(ValueError, match="u_lo|u_hi"):
        policy_weight_subsidy(u_lo, u_hi)


def test_policy_weight_subsidy_band_mask():
    # Use a grid strictly interior to the band boundaries so floating-
    # point jitter on ``linspace`` boundary values cannot flip the
    # mask in edge cases (e.g. `0.2 >= 0.2` returning False due to
    # 0.2000000000000001).
    u = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    w = policy_weight_subsidy(0.2, 0.6)(u)
    # Hits u in [0.2, 0.6]: 0.25, 0.35, 0.45, 0.55
    np.testing.assert_array_equal(
        w,
        np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=float),
    )


@pytest.mark.parametrize("shift", [-2.0, -1.0, 0.0, 1.0, 2.0])
def test_policy_weight_prte_rejects_bad_shift(shift):
    with pytest.raises(ValueError, match="shift"):
        policy_weight_prte(shift)


def test_policy_weight_prte_symmetric_around_half():
    # shift=0.4 -> band [0.3, 0.7]. Use interior-of-cell grid to
    # dodge floating-point boundary sensitivity on 0.3 / 0.7.
    u = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    w = policy_weight_prte(0.4)(u)
    # Hits u in [0.3, 0.7]: 0.35, 0.45, 0.55, 0.65
    np.testing.assert_array_equal(
        w,
        np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=float),
    )


def test_policy_weight_marginal_rejects_invalid_args():
    with pytest.raises(ValueError, match="u_star"):
        policy_weight_marginal(1.5)
    with pytest.raises(ValueError, match="bandwidth"):
        policy_weight_marginal(0.5, bandwidth=0.0)


def test_policy_weight_marginal_narrow_band_mask():
    # marginal at u=0.5 with bw=0.1 → band [0.4, 0.6]. Use interior
    # grid to avoid FP-boundary ambiguity on 0.4 / 0.6.
    u = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    w = policy_weight_marginal(0.5, bandwidth=0.1)(u)
    assert w.sum() == 2.0  # 0.45 and 0.55 are in band


# ---------------------------------------------------------------------------
# policy_effect: contract + parity with `.ate`
# ---------------------------------------------------------------------------


def test_policy_effect_ate_weight_matches_native_ate(mte_result):
    """policy_effect with uniform weights should be *numerically
    identical* to the internally-computed .ate. Both use
    trapezoidal integration on the same u_grid, so they must
    agree to floating-point precision."""
    pe = mte_result.policy_effect(policy_weight_ate(), label="ate")
    assert abs(pe["estimate"] - mte_result.ate) < 1e-8


def test_policy_effect_low_band_higher_than_high_band(mte_result):
    """Decreasing MTE DGP: subsidising low-u units should produce
    a higher policy effect than subsidising high-u units."""
    pe_low = mte_result.policy_effect(
        policy_weight_subsidy(0.05, 0.3),
        label="low",
    )
    pe_high = mte_result.policy_effect(
        policy_weight_subsidy(0.7, 0.95),
        label="high",
    )
    assert pe_low["estimate"] > pe_high["estimate"]


def test_policy_effect_reports_the_weight_it_used(mte_result):
    stylised = mte_result.policy_effect(policy_weight_prte(0.4))
    assert stylised["weight"]["kind"] == "stylised"
    p = np.asarray(mte_result.model_info["propensity"], dtype=float)
    chv = mte_result.policy_effect(policy_weight_prte(0.1, propensity=p))
    assert chv["weight"]["kind"] == "chv_prte"
    m = mte_result.policy_effect(policy_weight_marginal(propensity=p))
    assert m["weight"]["mtefe"] == "mprte2"
    # a plain callable carries no description
    assert "weight" not in mte_result.policy_effect(lambda u: np.ones_like(u))


def test_policy_effect_returns_expected_keys(mte_result):
    pe = mte_result.policy_effect(policy_weight_ate(), label="test")
    for k in ("label", "estimate", "std_error", "hdi_low", "hdi_high", "prob_positive"):
        assert k in pe
    assert pe["label"] == "test"
    assert pe["hdi_low"] <= pe["estimate"] <= pe["hdi_high"]


def test_policy_effect_rope(mte_result):
    pe = mte_result.policy_effect(
        policy_weight_ate(),
        rope=(-0.1, 0.1),
    )
    assert "prob_rope" in pe
    assert 0.0 <= pe["prob_rope"] <= 1.0


def test_policy_effect_rejects_wrong_shape_weights(mte_result):
    def _bad(u):
        return np.ones(len(u) + 1)

    with pytest.raises(ValueError, match="shape"):
        mte_result.policy_effect(_bad)


def test_policy_effect_rejects_zero_weight(mte_result):
    def _zeros(u):
        return np.zeros_like(u)

    with pytest.raises(ValueError, match="zero"):
        mte_result.policy_effect(_zeros)


# ---------------------------------------------------------------------------
# Joint first-stage mode
# ---------------------------------------------------------------------------


def test_bayes_mte_joint_runs(decreasing_mte_data):
    r = bayes_mte(
        decreasing_mte_data,
        y="y",
        treat="d",
        instrument="z",
        first_stage="joint",
        poly_u=2,
        draws=300,
        tune=300,
        chains=2,
        progressbar=False,
        random_state=17,
    )
    assert r.model_info["first_stage"] == "joint"
    assert "joint" in r.method.lower()
    assert np.isfinite(r.ate)


def test_bayes_mte_joint_vs_plugin_similar_ate(decreasing_mte_data):
    r_plugin = bayes_mte(
        decreasing_mte_data,
        y="y",
        treat="d",
        instrument="z",
        first_stage="plugin",
        poly_u=2,
        draws=300,
        tune=300,
        chains=2,
        progressbar=False,
        random_state=18,
    )
    r_joint = bayes_mte(
        decreasing_mte_data,
        y="y",
        treat="d",
        instrument="z",
        first_stage="joint",
        poly_u=2,
        draws=300,
        tune=300,
        chains=2,
        progressbar=False,
        random_state=18,
    )
    # On a well-specified DGP the two posterior means should be
    # within a wide tolerance (plug-in and joint agree asymptotically)
    assert abs(r_plugin.ate - r_joint.ate) < 1.0


def test_bayes_mte_invalid_first_stage_raises(decreasing_mte_data):
    with pytest.raises(ValueError, match="first_stage"):
        bayes_mte(
            decreasing_mte_data,
            y="y",
            treat="d",
            instrument="z",
            first_stage="bogus",
            draws=50,
            tune=50,
            chains=1,
            progressbar=False,
        )


# ---------------------------------------------------------------------------
# Top-level exports
# ---------------------------------------------------------------------------


def test_policy_weight_helpers_at_top_level():
    assert inspect.unwrap(sp.policy_weight_ate) is inspect.unwrap(policy_weight_ate)
    assert inspect.unwrap(sp.policy_weight_subsidy) is inspect.unwrap(
        policy_weight_subsidy
    )
    assert inspect.unwrap(sp.policy_weight_prte) is inspect.unwrap(policy_weight_prte)
    assert inspect.unwrap(sp.policy_weight_marginal) is inspect.unwrap(
        policy_weight_marginal
    )
    # v0.9.11 addition
    from statspai.bayes import policy_weight_observed_prte

    assert inspect.unwrap(sp.policy_weight_observed_prte) is inspect.unwrap(
        policy_weight_observed_prte
    )


# ---------------------------------------------------------------------------
# v0.9.11: CHV-2011 observed-propensity PRTE
# ---------------------------------------------------------------------------


def test_policy_weight_observed_prte_returns_callable():
    rng = np.random.default_rng(0)
    p_sample = rng.uniform(0, 1, 100)
    w_fn = sp.policy_weight_observed_prte(p_sample, shift=0.2)
    assert callable(w_fn)
    weights = w_fn(np.linspace(0, 1, 11))
    assert weights.shape == (11,)
    assert (weights >= 0).all()  # clipped at 0


def test_policy_weight_observed_prte_uniform_sample_is_approximately_flat():
    """CHV-2011 weight on uniform propensity + positive shift=0.2:
    the correct formula ``[F_P(u) - F_P(u-Δ)]/Δ`` on ``Uniform(0,1)``
    gives ``min(u, Δ)/Δ`` on ``[0, Δ]`` (linearly ramping 0→1) and
    ``1`` on ``[Δ, 1]`` — a trapezoid-on-the-left with a long flat
    plateau. The KDE smooths the ramp slightly but the plateau on
    ``[Δ, 1]`` should be close to 1.

    This test guards against the common confusion where the
    *density-difference* formula ``(f(u) - f(u-Δ))/Δ`` is used
    instead — that would give ≈ 0 on the plateau and spikes at the
    support boundary (derivative of density)."""
    rng = np.random.default_rng(1)
    p_sample = rng.uniform(0, 1, 2000)  # large sample → smooth KDE
    w_fn = sp.policy_weight_observed_prte(p_sample, shift=0.2)
    # Plateau region: u ∈ [0.3, 0.8], well inside [Δ=0.2, 1.0]
    plateau_u = np.linspace(0.3, 0.8, 11)
    plateau_w = w_fn(plateau_u)
    # On the plateau, correct CHV weight ≈ 1.0 (with KDE smoothing)
    assert np.all(
        plateau_w > 0.7
    ), f"Plateau weights should be ≈ 1.0; got min={plateau_w.min():.3f}"
    assert np.all(
        plateau_w < 1.3
    ), f"Plateau weights should be ≈ 1.0; got max={plateau_w.max():.3f}"


def test_policy_weight_observed_prte_contraction_mirrors_the_expansion():
    """``[F(u) - F(u - d)] / d`` is non-negative for either sign of ``d``, and
    contracting by ``|d|`` puts at ``u`` what expanding puts at ``u + |d|``."""
    p_sample = np.random.default_rng(10).uniform(0, 1, 1000)
    grid = np.linspace(0.3, 0.8, 11)
    down = sp.policy_weight_observed_prte(p_sample, shift=-0.2)(grid)
    up = sp.policy_weight_observed_prte(p_sample, shift=0.2)(grid + 0.2)
    assert np.all(down > 0)
    np.testing.assert_allclose(down, up, rtol=1e-10)


def test_policy_weight_observed_prte_rejects_out_of_bounds_sample():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        sp.policy_weight_observed_prte(np.array([0.5, 1.5]), shift=0.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        sp.policy_weight_observed_prte(np.array([-0.1, 0.5]), shift=0.1)


def test_policy_weight_observed_prte_rejects_tiny_sample():
    with pytest.raises(ValueError, match="at least 2"):
        sp.policy_weight_observed_prte(np.array([0.5]), shift=0.1)


@pytest.mark.parametrize("shift", [-2.0, -1.0, 0.0, 1.0, 2.0])
def test_policy_weight_observed_prte_rejects_bad_shift(shift):
    rng = np.random.default_rng(2)
    p_sample = rng.uniform(0, 1, 50)
    with pytest.raises(ValueError, match="shift"):
        sp.policy_weight_observed_prte(p_sample, shift=shift)


def test_policy_weight_observed_prte_integrates_with_policy_effect(mte_result):
    """End-to-end: build a KDE weight on a synthetic propensity
    sample, feed into `policy_effect`, verify it returns a finite
    posterior summary."""
    rng = np.random.default_rng(3)
    # Fake propensity sample (unrelated to the fit; we're only
    # testing that the plumbing works end-to-end)
    p_sample = rng.uniform(0.1, 0.9, 200)
    w_fn = sp.policy_weight_observed_prte(p_sample, shift=0.1)
    pe = mte_result.policy_effect(w_fn, label="chv_prte")
    assert np.isfinite(pe["estimate"])
    assert pe["hdi_low"] <= pe["estimate"] <= pe["hdi_high"]
