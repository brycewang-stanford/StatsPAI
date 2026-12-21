"""Dependency-light policy-weight builder contracts."""

from __future__ import annotations

import numpy as np

import statspai as sp


def test_policy_weight_builders_return_expected_masks_and_shapes():
    u = np.array([0.05, 0.25, 0.35, 0.45, 0.55, 0.65, 0.85])

    subsidy = sp.policy_weight_subsidy(0.2, 0.6)(u)
    prte = sp.policy_weight_prte(0.4)(u)
    marginal = sp.policy_weight_marginal(0.5, bandwidth=0.1)(u)

    np.testing.assert_allclose(subsidy, [0, 1, 1, 1, 1, 0, 0])
    np.testing.assert_allclose(prte, [0, 0, 1, 1, 1, 1, 0])
    np.testing.assert_allclose(marginal, [0, 0, 0, 1, 1, 0, 0])

    propensity = np.linspace(0.05, 0.95, 20)
    observed = sp.policy_weight_observed_prte(propensity, shift=0.2)(u)
    np.testing.assert_allclose(len(observed), len(u))
    assert np.isfinite(observed).all()


# --- propensity= (2026-12-22) ---------------------------------------------

import pytest  # noqa: E402

P = np.array([0.12, 0.31, 0.33, 0.58, 0.74, 0.74, 0.91])


def test_stylised_builders_say_they_are_stylised():
    for w in (sp.policy_weight_prte(0.2), sp.policy_weight_marginal(0.5)):
        assert w.policy_weight_info["kind"] == "stylised"
        assert "not" in w.policy_weight_info["note"]
    # the default window half-width is still 0.05
    w = sp.policy_weight_marginal(0.5)(np.array([0.44, 0.46, 0.54, 0.56]))
    np.testing.assert_array_equal(w, [0, 1, 1, 0])


def test_prte_with_propensity_is_the_empirical_distribution_formula():
    # [F_n(u) - F_n(u - 0.2)] / 0.2 by hand: scores in (u - 0.2, u]
    u = np.array([0.31, 0.5, 0.74, 1.0])
    expected = np.array([2, 2, 3, 1]) / (P.size * 0.2)
    np.testing.assert_allclose(sp.policy_weight_prte(0.2, propensity=P)(u), expected)
    # a contraction counts scores in (u, u + 0.2], still non-negative
    expected_down = np.array([1, 1, 1, 0]) / (P.size * 0.2)
    np.testing.assert_allclose(
        sp.policy_weight_prte(-0.2, propensity=P)(u), expected_down
    )


def test_marginal_cells_tile_the_grid_and_integrate_to_one():
    grid = np.linspace(0.05, 0.95, 10)  # cells of width 0.1 covering [0, 1)
    w = sp.policy_weight_marginal(propensity=P)  # additive: lambda = 1
    np.testing.assert_allclose(np.sum(w(grid) * 0.1), 1.0)
    # each cell holds the share of scores nearest its centre
    np.testing.assert_allclose(
        # right-closed cells (k/10, (k+1)/10]; no score sits on an edge
        w(grid) * 0.1,
        np.bincount(np.ceil(P * 10).astype(int) - 1, minlength=10) / 7,
    )
    # an explicit window replaces the cells
    w_bw = sp.policy_weight_marginal(propensity=P, bandwidth=0.02)
    np.testing.assert_allclose(w_bw(np.array([0.32, 0.5])), [2 / (7 * 0.04), 0.0])


def test_marginal_observation_weights_follow_lambda():
    w = sp.policy_weight_marginal(propensity=P, policy="proportional")
    np.testing.assert_allclose(w.observation_weights, P / P.sum())
    w = sp.policy_weight_marginal(propensity=P, policy="index", link="logit")
    np.testing.assert_allclose(w.observation_weights, P * (1 - P) / np.sum(P * (1 - P)))
    assert w.policy_weight_info["mtefe"] == "mprte1"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "u_star is required"),
        ({"u_star": 0.5, "policy": "index"}, "needs propensity"),
        ({"u_star": 0.5, "link": "logit"}, "needs propensity"),
        ({"u_star": 0.5, "propensity": P}, "stylised window only"),
        ({"propensity": P, "policy": "bogus"}, "policy must be"),
        ({"propensity": P, "policy": "index", "link": "lpm"}, "link must be"),
        ({"propensity": P, "policy": lambda q: -q}, "non-negative"),
        ({"propensity": P, "policy": lambda q: 0 * q}, "zero at every"),
        ({"propensity": P, "bandwidth": 0.0}, "bandwidth must be positive"),
        ({"propensity": np.array([0.2, 1.3])}, r"lie in \[0, 1\]"),
        ({"propensity": np.array([0.2, np.nan])}, "NaN"),
    ],
)
def test_marginal_rejects_inconsistent_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sp.policy_weight_marginal(**kwargs)


def test_marginal_cells_need_two_grid_points():
    w = sp.policy_weight_marginal(propensity=P)
    with pytest.raises(ValueError, match="two distinct grid points"):
        w(np.array([0.5]))


def test_prte_rejects_bad_propensity():
    with pytest.raises(ValueError, match="at least one score"):
        sp.policy_weight_prte(0.1, propensity=np.array([]))
