"""Smoke tests for sp.causal_rl namespace."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def test_causal_rl_benchmark():
    res = sp.causal_rl_benchmark(
        name="confounded_bandit",
        n_episodes=200,
        seed=0,
    )
    assert isinstance(res, sp.BanditBenchmarkResult)
    np.testing.assert_allclose(
        [res.optimal_value, res.transitions["reward"].mean()],
        [1.5, 1.25338281],
    )
    assert len(res.transitions) == 200
    assert res.optimal_policy[0] == 1


def test_causal_rl_benchmark_unknown():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        sp.causal_rl_benchmark(name="invalid_name", n_episodes=10)


def test_causal_dqn():
    bench = sp.causal_rl_benchmark(
        name="confounded_routing",
        n_episodes=300,
        seed=42,
    )
    res = sp.causal_dqn(
        bench.transitions,
        state="state",
        action="action",
        reward="reward",
        next_state="next_state",
        gamma_bound=0.05,
        n_iter=600,  # 0.9025 ** 600: converged far below rounding
        lr=1.0,
    )
    assert isinstance(res, sp.CausalDQNResult)
    # reward for arriving in state 2, s' = (s + a) mod 3: move up from 0 and
    # 1, stay in 2
    np.testing.assert_allclose(res.policy, [1, 1, 0])
    # The converged table solves the empirical MDP of the log: under the
    # greedy policy, V = (I - d P_pi)^{-1} r_pi with cell-mean rewards and
    # the (here deterministic) transitions, d = 0.95 * (1 - 0.05).
    t = bench.transitions
    d = 0.95 * (1 - 0.05)
    r_pi = np.array(
        [
            t.loc[(t["state"] == s) & (t["action"] == a), "reward"].mean()
            for s, a in enumerate(res.policy)
        ]
    )
    P_pi = np.zeros((3, 3))
    for s, a in enumerate(res.policy):
        P_pi[s, (s + a) % 3] = 1.0
    v = np.linalg.solve(np.eye(3) - d * P_pi, r_pi)
    np.testing.assert_allclose(res.q_table.max(axis=1), v, rtol=1e-9)
    # ... and what is left of the squared TD error is the spread of the
    # rewards around their cell means (the next state is a function of the
    # cell). Through 1.60.0 only the last transition of each cell was used.
    cell_mean = t.groupby(["state", "action"])["reward"].transform("mean")
    np.testing.assert_allclose(
        res.final_bellman_error, np.mean((t["reward"] - cell_mean) ** 2), rtol=1e-9
    )
    assert res.policy.shape == (3,)
    assert res.q_table.shape[1] == 2


def test_causal_dqn_invalid_gamma():
    df = pd.DataFrame(
        {
            "s": [0, 1],
            "a": [0, 1],
            "r": [1.0, 0.5],
            "sp": [1, 0],
        }
    )
    with pytest.raises(ValueError, match="gamma_bound"):
        sp.causal_dqn(
            df, state="s", action="a", reward="r", next_state="sp", gamma_bound=1.5
        )


def test_offline_safe_policy():
    rng = np.random.default_rng(0)
    n = 200
    s = rng.integers(0, 3, size=n)
    a = rng.integers(0, 2, size=n)
    r = (a == 1).astype(float) + 0.1 * rng.standard_normal(n)
    c = (a == 1).astype(float) * 0.8 + 0.05 * rng.standard_normal(n)
    df = pd.DataFrame({"s": s, "a": a, "r": r, "cost": c})
    res = sp.offline_safe_policy(
        df,
        state="s",
        action="a",
        reward="r",
        cost="cost",
        cost_threshold=0.5,
    )
    assert isinstance(res, sp.OfflineSafeResult)
    np.testing.assert_allclose(res.policy, [0, 0, 0])
    np.testing.assert_allclose(
        [res.expected_reward, res.expected_cost],
        [-0.01671979, 0.00331091],
        atol=1e-8,
    )
    # With threshold=0.5 and a=1 cost ~0.8, policy should pick a=0 (cheaper)
    assert (res.policy == 0).all()

    # discount has no effect on a one-step rule; a caller who sets it is told
    with pytest.warns(UserWarning, match="discount=0.5 has no effect"):
        other = sp.offline_safe_policy(
            df,
            state="s",
            action="a",
            reward="r",
            cost="cost",
            cost_threshold=0.5,
            discount=0.5,
        )
    assert other.expected_reward == res.expected_reward
