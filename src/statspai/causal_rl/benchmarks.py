"""
Five simulated logs for trying out policy-learning code.

* ``confounded_bandit``: two arms, hidden ``U`` moves action and reward
* ``confounded_targeting``: treat or not in three segments, hidden ``U``
  moves action and reward
* ``confounded_dosage``: five doses assigned at random, ``U`` moves the
  reward only
* ``confounded_pricing``: five prices assigned at random, a demand shock
  moves the reward only
* ``confounded_routing``: three states, two random actions, no ``U``

Only the first two are confounded, whatever the names say. The designs are
StatsPAI's own. The survey of Cunha, Liu, French & Mian (2025, arXiv
2512.18135) [@cunha2025unifying] is background reading and not their source.
Nothing is run on the data, and no regret is computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin


@dataclass
class BanditBenchmarkResult(ResultProtocolMixin):
    """Output of :func:`causal_rl_benchmark`.

    Holds the simulated transitions, the optimal policy of the simulated
    model (``optimal_policy``, one action per state) with its long-run mean
    reward per step (``optimal_value``), and the name of a StatsPAI function
    that accepts the data (``suggested_evaluator``). That function is not
    claimed to remove the confounding.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.causal_rl_benchmark(
    ...     name='confounded_bandit', n_episodes=200, seed=0)
    >>> type(res).__name__
    'BanditBenchmarkResult'
    >>> res.suggested_evaluator
    'sp.causal_dqn'
    >>> res.transitions['action'].isin([0, 1]).all().item()
    True
    """

    benchmark: str
    transitions: pd.DataFrame
    optimal_policy: np.ndarray
    optimal_value: float
    suggested_evaluator: str

    def summary(self) -> str:
        return (
            f"Causal-RL Benchmark: {self.benchmark}\n"
            "=" * 42 + "\n"
            f"  Transitions     : {len(self.transitions)}\n"
            f"  Optimal value   : {self.optimal_value:+.4f}\n"
            f"  Optimal policy  : {self.optimal_policy[:5]}...\n"
            f"  Function to try : {self.suggested_evaluator}\n"
        )


def causal_rl_benchmark(
    name: str = "confounded_bandit",
    n_episodes: int = 1000,
    confounding_strength: float = 0.5,
    seed: int = 0,
) -> BanditBenchmarkResult:
    """
    Simulate a logged decision problem with a known best action.

    Only ``'confounded_bandit'`` and ``'confounded_targeting'`` have a
    hidden variable that moves both the action and the reward. In the other
    three the logged action is random.

    Parameters
    ----------
    name : {'confounded_bandit', 'confounded_dosage', 'confounded_pricing',
            'confounded_targeting', 'confounded_routing'}
    n_episodes : int, default 1000
    confounding_strength : float in [0, 1], default 0.5
        Coefficient of the hidden variable. It moves the action and the
        reward in ``'confounded_bandit'`` and ``'confounded_targeting'``,
        only the reward in ``'confounded_dosage'`` and
        ``'confounded_pricing'``, and has no effect in
        ``'confounded_routing'``.
    seed : int
        Seed of the simulation.

    Returns
    -------
    BanditBenchmarkResult

    Notes
    -----
    ``optimal_policy`` maximises the expected discounted reward for every
    discount factor in (0, 1). Where two actions are equally good the
    smaller label is listed; this happens only in states 0 and 2 of
    ``'confounded_targeting'``, where treating has no effect.

    ``optimal_value`` is the long-run mean reward per step under
    ``optimal_policy`` when the first state is drawn as in the log. In the
    three designs with one state it is the mean reward of the best action.
    In ``'confounded_targeting'`` the state never changes and treating pays
    0.5 in one of three equally likely segments, so the value is 1/6. In
    ``'confounded_routing'`` the policy ``[1, 1, 0]`` reaches state 2 from
    every state and stays there, earning 1 per step.

    .. versionchanged:: 1.61.0
        ``'confounded_routing'`` listed ``[0, 1, 0]``, which never leaves
        state 0 and is worse at every positive discount factor.
        ``'confounded_targeting'`` listed the value 0.5 of the one segment
        that responds, which is not the value of the listed policy.

    References
    ----------
    Background: Cunha, Liu, French and Mian (2025), arXiv:2512.18135.
    [@cunha2025unifying]

    Examples
    --------
    Generate a confounded two-arm bandit and inspect the transition table:

    >>> import statspai as sp
    >>> res = sp.causal_rl_benchmark(
    ...     name='confounded_bandit', n_episodes=200, seed=0)
    >>> res.benchmark
    'confounded_bandit'
    >>> len(res.transitions)
    200
    >>> list(res.transitions.columns)
    ['state', 'action', 'reward', 'next_state']
    >>> res.optimal_value
    1.5
    >>> res.optimal_policy.tolist()
    [1]
    >>> print(res.summary())  # doctest: +SKIP
    """
    rng = np.random.default_rng(seed)
    if name == "confounded_bandit":
        U = rng.standard_normal(n_episodes)
        # Behaviour: action depends on U; arm 1 better in expectation
        A = (
            rng.uniform(size=n_episodes) < (0.5 + confounding_strength * np.tanh(U))
        ).astype(int)
        R = (
            1.0
            + 0.5 * A
            + confounding_strength * U
            + rng.standard_normal(n_episodes) * 0.1
        )
        df = pd.DataFrame(
            {
                "state": np.zeros(n_episodes, dtype=int),
                "action": A,
                "reward": R,
                "next_state": np.zeros(n_episodes, dtype=int),
            }
        )
        opt_policy = np.array([1])
        opt_value = 1.5
        evaluator = "sp.causal_dqn"
    elif name == "confounded_dosage":
        # Discretise dose into 5 levels; reward = inverted U-shape + confounder
        D = rng.integers(0, 5, size=n_episodes)
        U = rng.standard_normal(n_episodes)
        R = (
            -((D - 2.0) ** 2)
            + confounding_strength * U
            + rng.standard_normal(n_episodes) * 0.2
        )
        df = pd.DataFrame(
            {
                "state": np.zeros(n_episodes, dtype=int),
                "action": D,
                "reward": R,
                "next_state": np.zeros(n_episodes, dtype=int),
            }
        )
        opt_policy = np.array([2])
        opt_value = 0.0
        evaluator = "sp.causal_dqn"
    elif name == "confounded_pricing":
        prices = rng.integers(0, 5, size=n_episodes)
        demand_shock = rng.standard_normal(n_episodes)
        R = (5 - prices) * (
            1 + 0.1 * confounding_strength * demand_shock
        ) + 0.1 * rng.standard_normal(n_episodes)
        df = pd.DataFrame(
            {
                "state": np.zeros(n_episodes, dtype=int),
                "action": prices,
                "reward": R,
                "next_state": np.zeros(n_episodes, dtype=int),
            }
        )
        opt_policy = np.array([0])
        opt_value = 5.0
        evaluator = "sp.causal_dqn or sp.policy_tree"
    elif name == "confounded_targeting":
        X = rng.integers(0, 3, size=n_episodes)
        U = rng.standard_normal(n_episodes)
        T = (
            rng.uniform(size=n_episodes) < (0.3 + confounding_strength * (U > 0))
        ).astype(int)
        R = (
            0.5 * T * (X == 1)
            + confounding_strength * U
            + 0.1 * rng.standard_normal(n_episodes)
        )
        df = pd.DataFrame(
            {
                "state": X,
                "action": T,
                "reward": R,
                "next_state": X,
            }
        )
        opt_policy = np.array([0, 1, 0])  # treat only state==1
        opt_value = 0.5 / 3.0  # 0.5 in one of three equally likely segments
        evaluator = "sp.policy_tree"
    elif name == "confounded_routing":
        S = rng.integers(0, 3, size=n_episodes)
        A = rng.integers(0, 2, size=n_episodes)
        Sp = (S + A) % 3
        R = (Sp == 2).astype(float) + 0.1 * rng.standard_normal(n_episodes)
        df = pd.DataFrame(
            {
                "state": S,
                "action": A,
                "reward": R,
                "next_state": Sp,
            }
        )
        # 0 -> 1 -> 2, then stay in state 2 and collect 1 per step.
        opt_policy = np.array([1, 1, 0])
        opt_value = 1.0
        evaluator = "sp.causal_dqn"
    else:
        raise ValueError(
            f"Unknown benchmark: {name!r}. Available: confounded_bandit, "
            f"confounded_dosage, confounded_pricing, confounded_targeting, "
            f"confounded_routing."
        )

    return BanditBenchmarkResult(
        benchmark=name,
        transitions=df,
        optimal_policy=opt_policy,
        optimal_value=float(opt_value),
        suggested_evaluator=evaluator,
    )
