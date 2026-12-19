"""
One-step policy from logged data with a cost limit in every state.

``sp.offline_safe_policy`` picks, state by state, the logged action with the
largest mean reward among those whose mean cost is within the limit. There
is no dynamic programming, no Lagrange multiplier and no confidence bound.

It is not the method of Chemingui et al. (2025, arXiv 2510.22027)
[@chemingui2025online], which learns a multi-step policy under a cumulative
cost constraint by combining offline reinforcement learning with online
optimisation of the multiplier.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin


@dataclass
class OfflineSafeResult(ResultProtocolMixin):
    """Output of :func:`offline_safe_policy`.

    Holds the action chosen in each state (``policy``), the mean reward and
    mean cost of the chosen cells averaged with equal weight over the logged
    states (``expected_reward``, ``expected_cost``), the cost limit, and
    whether that average cost is within the limit (``feasible``).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> df = pd.DataFrame({
    ...     "state": rng.integers(0, 3, n),
    ...     "action": rng.integers(0, 2, n),
    ...     "reward": rng.integers(0, 2, n) * 1.0 + rng.normal(0, 0.5, n),
    ...     "cost": rng.integers(0, 2, n) * 0.3 + rng.normal(0, 0.1, n),
    ... })
    >>> res = sp.offline_safe_policy(df, state="state", action="action",
    ...                              reward="reward", cost="cost",
    ...                              cost_threshold=0.5)
    >>> isinstance(res, sp.OfflineSafeResult)
    True
    >>> bool(res.feasible)
    True
    >>> bool(res.expected_cost <= res.cost_threshold)
    True
    """

    policy: np.ndarray
    expected_reward: float
    expected_cost: float
    cost_threshold: float
    feasible: bool

    def summary(self) -> str:
        status = "FEASIBLE" if self.feasible else "INFEASIBLE"
        return (
            "Offline Safe Policy\n"
            "=" * 42 + "\n"
            f"  Status          : {status}\n"
            f"  Expected reward : {self.expected_reward:+.4f}\n"
            f"  Expected cost   : {self.expected_cost:.4f} "
            f"(threshold {self.cost_threshold:.4f})\n"
            f"  Policy (first 5): {self.policy[:5]}\n"
        )


def offline_safe_policy(
    data: pd.DataFrame,
    state: str,
    action: str,
    reward: str,
    cost: str,
    cost_threshold: float = 0.5,
    discount: float = 0.95,
    n_iter: int = 100,
    seed: int = 0,
) -> OfflineSafeResult:
    """
    Best logged action per state subject to a limit on its mean cost.

    This is a one-step rule on cell means. It is not the offline safe
    reinforcement learning of Chemingui et al. (2025), which optimises a
    multi-step policy under a cumulative cost constraint. Later states, the
    sampling error of the mean costs and unobserved confounding are all
    ignored.

    Parameters
    ----------
    data : pd.DataFrame
        Logged rows (state, action, reward, cost).
    state, action, reward, cost : str
        Column names. state and action must be discrete.
    cost_threshold : float, default 0.5
        Largest mean cost an action may have in a state.
    discount : float, default 0.95
        Unused. Rewards and costs are one-step cell means, so there is
        nothing to discount. A value other than the default warns.
    n_iter : int
        Unused. The rule is a single pass over the states.
    seed : int
        Unused. The rule is deterministic.

    Notes
    -----
    In each state the policy is the logged action with the largest mean
    reward among those whose mean cost is at most ``cost_threshold`` (the
    cheapest logged action if none qualifies). Actions never logged in a
    state are not candidates. ``expected_reward`` and ``expected_cost``
    average the chosen cells with equal weight on every logged state.
    ``feasible`` refers to that average, so it can be true while the
    fallback in some state exceeds the limit. The cost limit applies to
    sample means, with no allowance for how noisy they are.

    Returns
    -------
    OfflineSafeResult

    References
    ----------
    Related work, not implemented here: Chemingui et al. (2025),
    arXiv:2510.22027. [@chemingui2025online]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> df = pd.DataFrame({
    ...     "state": rng.integers(0, 3, n),
    ...     "action": rng.integers(0, 2, n),
    ...     "reward": rng.integers(0, 2, n) * 1.0 + rng.normal(0, 0.5, n),
    ...     "cost": rng.integers(0, 2, n) * 0.3 + rng.normal(0, 0.1, n),
    ... })
    >>> res = sp.offline_safe_policy(df, state="state", action="action",
    ...                              reward="reward", cost="cost",
    ...                              cost_threshold=0.5)
    >>> int(res.policy.shape[0])      # one action per visited state
    3
    >>> bool(res.feasible)
    True
    """
    if discount != 0.95:
        warnings.warn(
            f"offline_safe_policy: discount={discount!r} has no effect. The "
            "policy maximises the one-step mean reward and ignores later "
            "states.",
            UserWarning,
            stacklevel=2,
        )
    df = data[[state, action, reward, cost]].dropna().reset_index(drop=True)
    S = df[state].astype(int).to_numpy()
    A = df[action].astype(int).to_numpy()
    R = df[reward].to_numpy(float)
    C = df[cost].to_numpy(float)

    n_states = int(S.max() + 1)
    n_actions = int(A.max() + 1)

    # Estimate Q_reward and Q_cost per (s, a) by simple averaging
    Q_r = np.zeros((n_states, n_actions))
    Q_c = np.zeros((n_states, n_actions))
    counts: np.ndarray = np.zeros((n_states, n_actions))
    for s, a, r, c in zip(S, A, R, C):
        Q_r[s, a] += r
        Q_c[s, a] += c
        counts[s, a] += 1
    # An action the log never tried in a state has no estimate: its cells
    # of Q_r and Q_c stay at 0, which is not evidence that it is free and
    # worth nothing. Through 1.60.0 such an action counted as feasible at
    # cost 0 and was chosen whenever the logged actions had negative mean
    # reward or broke the budget.
    visited = counts > 0
    counts = np.where(visited, counts, 1.0)
    Q_r /= counts
    Q_c /= counts

    # Safe policy: argmax Q_r subject to Q_c <= threshold
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        seen = visited[s]
        if not seen.any():
            continue  # state label absent from the log: nothing to choose
        # Mask infeasible actions
        mask = seen & (Q_c[s] <= cost_threshold)
        if mask.any():
            # Best feasible
            q = np.where(mask, Q_r[s], -np.inf)
            policy[s] = int(np.argmax(q))
        else:
            # Fall back to cheapest
            policy[s] = int(np.argmin(np.where(seen, Q_c[s], np.inf)))

    # Evaluate policy: equal weight on every state the log contains
    states = np.flatnonzero(visited.any(axis=1))
    exp_r = float(np.mean([Q_r[s, policy[s]] for s in states]))
    exp_c = float(np.mean([Q_c[s, policy[s]] for s in states]))
    feasible = exp_c <= cost_threshold

    return OfflineSafeResult(
        policy=policy,
        expected_reward=exp_r,
        expected_cost=exp_c,
        cost_threshold=float(cost_threshold),
        feasible=feasible,
    )
