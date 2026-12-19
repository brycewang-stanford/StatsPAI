"""The optimum each ``sp.causal_rl_benchmark`` design declares is the optimum.

Known truth. The five designs are tabular decision problems whose next state
is a function of the state and the action, so every deterministic policy can
be priced exactly from the cell means of a long log with the confounding
switched off. The declared policy must be optimal at every discount factor
and the declared value must be its long-run mean reward per step.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

import statspai as sp

DESIGNS = {
    "confounded_bandit": ([1], 1.5),
    "confounded_dosage": ([2], 0.0),
    "confounded_pricing": ([0], 5.0),
    "confounded_targeting": ([0, 1, 0], 1.0 / 6.0),
    "confounded_routing": ([1, 1, 0], 1.0),
}
N = 60_000


def _model(name):
    """Cell-mean rewards, next states and start distribution of a log."""
    log = sp.causal_rl_benchmark(
        name=name, n_episodes=N, confounding_strength=0.0, seed=11
    ).transitions
    cells = log.groupby(["state", "action"])
    # Next states are deterministic in every design.
    assert (cells["next_state"].nunique() == 1).all()
    reward = cells["reward"].mean().unstack().to_numpy()
    nxt = cells["next_state"].first().unstack().to_numpy().astype(int)
    start = log["state"].value_counts(normalize=True).sort_index().to_numpy()
    return reward, nxt, start


def _discounted(policy, reward, nxt, d):
    s = np.arange(len(policy))
    P = np.zeros((len(s), len(s)))
    P[s, nxt[s, policy]] = 1.0
    return np.linalg.solve(np.eye(len(s)) - d * P, reward[s, policy])


@pytest.mark.parametrize("name", sorted(DESIGNS))
@pytest.mark.parametrize("d", [0.05, 0.5, 0.95])
def test_declared_policy_is_optimal_at_every_discount(name, d):
    out = sp.causal_rl_benchmark(name=name, n_episodes=10, seed=0)
    policy, _ = DESIGNS[name]
    np.testing.assert_array_equal(out.optimal_policy, policy)

    reward, nxt, _ = _model(name)
    # A cell mean has a Monte Carlo SE below 0.2 / sqrt(N / 15) = 0.0032;
    # 0.02 is six of them and is far below the smallest gap between two
    # actions that differ (0.5). A discounted sum carries it 1 / (1 - d) fold.
    noise = 0.02 / (1.0 - d)
    declared = _discounted(np.array(policy), reward, nxt, d)
    for other in product(range(reward.shape[1]), repeat=reward.shape[0]):
        v = _discounted(np.array(other), reward, nxt, d)
        assert np.all(declared >= v - noise), (other, v, declared)


@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_declared_value_is_the_long_run_mean_reward(name):
    out = sp.causal_rl_benchmark(name=name, n_episodes=10, seed=0)
    policy, value = DESIGNS[name]
    assert out.optimal_value == pytest.approx(value, abs=1e-12)

    reward, nxt, start = _model(name)
    # Follow the policy from every start state past the transient (at most
    # two steps here) and over a multiple of every possible cycle length.
    state = np.arange(len(policy))
    total = np.zeros(len(policy))
    for step in range(2 + 6):
        a = np.array(policy)[state]
        if step >= 2:
            total += reward[state, a]
        state = nxt[state, a]
    assert start @ (total / 6) == pytest.approx(value, abs=0.02)


def test_the_discounted_optimum_is_what_value_iteration_finds():
    bench = sp.causal_rl_benchmark(name="confounded_routing", n_episodes=3000, seed=5)
    fit = sp.causal_dqn(
        bench.transitions,
        state="state",
        action="action",
        reward="reward",
        next_state="next_state",
        gamma_bound=0.0,
        discount=0.9,
        lr=1.0,
        n_iter=400,
    )
    np.testing.assert_array_equal(fit.policy, bench.optimal_policy)
