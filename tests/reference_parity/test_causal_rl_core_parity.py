"""Tabular and linear causal-RL estimators against R.

The reference numbers are in ``_fixtures/causal_rl_core_R.json``, written by
``_fixtures/_generate_causal_rl_core_R.R`` from the three tables of
``_fixtures/_generate_causal_rl_core_data.py``. Nothing is random on either
side.

* ``sp.causal_dqn``: every sweep moves each (state, action) cell by ``lr``
  times the mean temporal-difference error of its logged transitions. With
  ``lr = 1`` that is value iteration on the empirical MDP of the log
  (cell-mean rewards, empirical transition frequencies) at the discount
  ``discount * (1 - gamma_bound)``. R ``MDPtoolbox`` solves the same MDP:
  ``mdp_policy_iteration`` gives the optimal values and policy from an exact
  linear solve, ``mdp_value_iteration(max_iter = k)`` the values after ``k``
  sweeps from zero.
* ``sp.counterfactual_policy_optimization``: ``stats::lm`` of the reward on
  state and action, each trajectory's reward recomputed at the target action
  with its own residual.
* ``sp.structural_mdp``: ``stats::lm`` without intercept of the next state
  and of the reward on (state, action), and a rollout of the fitted system.

There is no R or Stata package for the three methods by name (see
``scripts/parity_ceiling/dec20_mlcausal1.json`` for what was searched); what
is pinned here is the whole numeric content of each function against the R
solver of the same problem.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "causal_rl_core_R.json").read_text(encoding="utf-8"))


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FX / name, float_precision="round_trip")


def _num(values) -> np.ndarray:
    return np.array(values, dtype=float)


# Converged tables: the iteration error after n sweeps is below
# shrink ** n * max|Q| (shrink <= 0.9, n = 600: 1e-27), and the reference is
# an exact linear solve, so what is left is rounding in sums of 600 rewards.
RTOL_FIXED_POINT = 1e-11
# Same finite number of sweeps of the same operator on both sides.
RTOL_SWEEPS = 1e-12
# Least squares on 300 well-conditioned rows (QR in R, SVD in NumPy).
RTOL_OLS = 1e-10


@pytest.mark.parametrize("key", ["g10", "g00", "g50"])
@pytest.mark.parametrize("lr", [1.0, 0.5])
def test_causal_dqn_converges_to_the_mdptoolbox_solution(key, lr):
    ref = REF["dqn"][key]
    res = sp.causal_dqn(
        _csv("causal_rl_core_mdp.csv"),
        state="s",
        action="a",
        reward="r",
        next_state="s_next",
        gamma_bound=ref["gamma_bound"],
        discount=ref["discount"],
        n_iter=600 if lr == 1.0 else 1500,
        lr=lr,
    )
    np.testing.assert_allclose(res.q_table, _num(ref["Q"]), rtol=RTOL_FIXED_POINT)
    np.testing.assert_allclose(
        res.q_table.max(axis=1), _num(ref["V"]), rtol=RTOL_FIXED_POINT
    )
    np.testing.assert_array_equal(res.policy, ref["policy"])


@pytest.mark.parametrize("key", ["k3", "k10"])
def test_causal_dqn_sweeps_equal_value_iteration(key):
    ref = REF["dqn_sweeps"][key]
    assert ref["iter"] == ref["k"]
    res = sp.causal_dqn(
        _csv("causal_rl_core_mdp.csv"),
        state="s",
        action="a",
        reward="r",
        next_state="s_next",
        gamma_bound=0.1,
        discount=0.95,
        n_iter=ref["k"],
        lr=1.0,
    )
    np.testing.assert_allclose(
        res.q_table.max(axis=1), _num(ref["V"]), rtol=RTOL_SWEEPS
    )
    np.testing.assert_array_equal(res.policy, ref["policy"])


def test_causal_dqn_does_not_depend_on_row_order():
    # The mean update is a function of the multiset of transitions. Through
    # 1.60.0 only the last logged transition of each cell was used.
    log = _csv("causal_rl_core_mdp.csv")
    kw = dict(state="s", action="a", reward="r", next_state="s_next", n_iter=40)
    a = sp.causal_dqn(log, **kw)
    b = sp.causal_dqn(log.iloc[::-1].reset_index(drop=True), **kw)
    np.testing.assert_allclose(a.q_table, b.q_table, rtol=1e-12)
    np.testing.assert_allclose(a.final_bellman_error, b.final_bellman_error, rtol=1e-12)


def test_causal_dqn_ignores_actions_the_log_never_tried():
    # One state, rewards -1 (action 0) and -2 (action 1), action 2 never
    # logged: its cell stays at the initial 0 and must neither be the
    # policy nor enter the Bellman maximum. Q(0, a) = r_a + 0.5 * Q(0, 0),
    # so Q = (-2, -3).
    log = pd.DataFrame(
        {
            "s": [0, 0, 0, 0],
            "a": [0, 0, 1, 3],
            "r": [-1.0, -1.0, -2.0, -5.0],
            "s2": [0, 0, 0, 0],
        }
    )
    res = sp.causal_dqn(
        log,
        state="s",
        action="a",
        reward="r",
        next_state="s2",
        gamma_bound=0.0,
        discount=0.5,
        n_iter=200,
        lr=1.0,
    )
    np.testing.assert_allclose(res.q_table[0], [-2.0, -3.0, 0.0, -6.0], rtol=1e-12)
    assert res.policy[0] == 0


@pytest.mark.parametrize(
    "key, policy",
    [
        ("linear", lambda s: 0.3 + 0.5 * s),
        ("zero", lambda s: 0.0),
    ],
)
def test_counterfactual_policy_value_equals_lm(key, policy):
    ref = REF["cpo"][key]
    res = sp.counterfactual_policy_optimization(
        _csv("causal_rl_core_cpo.csv"),
        state="s",
        action="a",
        reward="r",
        target_policy=policy,
    )
    assert res.n_trajectories == REF["cpo"]["n"]
    np.testing.assert_allclose(
        res.expected_value_logged, float(ref["logged"]), rtol=1e-13
    )
    np.testing.assert_allclose(
        res.expected_value_target, float(ref["target"]), rtol=RTOL_OLS
    )
    np.testing.assert_allclose(
        res.improvement, float(ref["improvement"]), rtol=RTOL_OLS
    )


@pytest.mark.parametrize("key", ["smdp_explicit", "smdp_derived"])
def test_structural_mdp_equals_lm(key):
    ref = REF[key]
    data = _csv("causal_rl_core_smdp.csv")
    if key == "smdp_explicit":
        res = sp.structural_mdp(
            data,
            state_cols=["s1", "s2"],
            action_cols=["a"],
            reward="r",
            next_state_cols=["ns1", "ns2"],
        )
    else:
        res = sp.structural_mdp(
            data.drop(columns=["ns1", "ns2"]),
            state_cols=["s1", "s2"],
            action_cols=["a"],
            reward="r",
            time="t",
            trajectory="traj",
        )
    np.testing.assert_allclose(res.A, _num(ref["A"]), rtol=RTOL_OLS)
    np.testing.assert_allclose(res.B.ravel(), _num(ref["B"]), rtol=RTOL_OLS)
    np.testing.assert_allclose(res.reward_coef, _num(ref["reward_coef"]), rtol=RTOL_OLS)
    roll = res.counterfactual_rollout(
        np.array([1.0, -1.0]),
        policy=lambda s: np.array([-0.5 * s[0] + 0.25 * s[1]]),
        horizon=6,
    )
    r_ref = ref["rollout"]
    # six products of the fitted matrices: allow the OLS tolerance per step
    np.testing.assert_allclose(roll["states"], _num(r_ref["states"]), rtol=1e-9)
    np.testing.assert_allclose(
        roll["actions"].ravel(), _num(r_ref["actions"]), rtol=1e-9
    )
    np.testing.assert_allclose(roll["rewards"], _num(r_ref["rewards"]), rtol=1e-9)


# ---------------------------------------------------------------------------
# sp.offline_safe_policy: no R or Stata implementation (see the ledger);
# exact small cases instead.
# ---------------------------------------------------------------------------
def _safe_log() -> pd.DataFrame:
    # state 0: action 0 (reward 1, cost 0.2), action 1 (reward 3, cost 0.9)
    # state 1: action 0 (reward -2, cost 0.1), action 1 (reward -1, cost 0.4)
    # state 2: action 2 only (reward 4, cost 0)
    # action 2 is never logged in states 0 and 1
    rows = [
        (0, 0, 0.5, 0.1),
        (0, 0, 1.5, 0.3),
        (0, 1, 3.0, 0.9),
        (1, 0, -2.0, 0.1),
        (1, 1, -1.5, 0.5),
        (1, 1, -0.5, 0.3),
        (2, 2, 4.0, 0.0),
    ]
    return pd.DataFrame(rows, columns=["s", "a", "r", "c"])


@pytest.mark.parametrize(
    "threshold, policy, reward, cost",
    [
        # budget 0.5: state 0 keeps the cheap action, state 1 takes action 1
        (0.5, [0, 1, 2], (1.0 - 1.0 + 4.0) / 3, (0.2 + 0.4 + 0.0) / 3),
        # budget 1: the costly action of state 0 becomes admissible
        (1.0, [1, 1, 2], (3.0 - 1.0 + 4.0) / 3, (0.9 + 0.4 + 0.0) / 3),
        # budget 0.05: nothing qualifies in states 0 and 1, cheapest is taken
        (0.05, [0, 0, 2], (1.0 - 2.0 + 4.0) / 3, (0.2 + 0.1 + 0.0) / 3),
    ],
)
def test_offline_safe_policy_exact_cases(threshold, policy, reward, cost):
    res = sp.offline_safe_policy(
        _safe_log(),
        state="s",
        action="a",
        reward="r",
        cost="c",
        cost_threshold=threshold,
    )
    # State 1 has only negative rewards: the never-logged action 2 (cells at
    # 0) must not be chosen there, as it was through 1.60.0.
    np.testing.assert_array_equal(res.policy, policy)
    np.testing.assert_allclose(res.expected_reward, reward, rtol=1e-12)
    np.testing.assert_allclose(res.expected_cost, cost, rtol=1e-12)
    assert res.feasible == (cost <= threshold)
