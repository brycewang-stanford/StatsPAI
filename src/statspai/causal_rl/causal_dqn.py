"""
Tabular Q-learning on logged transitions with a shrunken discount factor.

``sp.causal_dqn`` runs damped value iteration on the empirical Markov
decision process of the log, with discount ``discount * (1 - gamma_bound)``.
There is no neural network, and shrinking the discount does not correct for
an unobserved confounder.

It is not the algorithm of Li, Zhang & Bareinboim (2025, arXiv 2510.21110)
[@li2025confounding]. Their causal Bellman equation gives a lower bound on
the value function. With the probability that the logged action differed
from the evaluated one, it charges the worst reward and the worst next
state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin


@dataclass
class CausalDQNResult(ResultProtocolMixin):
    """Output of tabular Q-learning (:func:`causal_dqn`).

    Attributes
    ----------
    q_table : numpy.ndarray
        Learned action-value table, shape ``(n_states, n_actions)``. A
        cell the log never visits stays at 0 and is not an estimate.
    policy : numpy.ndarray
        Greedy action for each state among the actions logged there,
        shape ``(n_states,)`` (0 for a state with no logged action).
    gamma_bound : float
        Shrinkage applied to the discount factor.
    n_iter : int
        Number of value-iteration sweeps performed.
    final_bellman_error : float
        Mean squared temporal-difference error at the last iteration.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> s = rng.integers(0, 3, size=n)
    >>> a = rng.integers(0, 2, size=n)
    >>> r = (a == s % 2).astype(float) + rng.normal(0, 0.1, size=n)
    >>> s_next = rng.integers(0, 3, size=n)
    >>> df = pd.DataFrame({'s': s, 'a': a, 'r': r, 's_next': s_next})
    >>> res = sp.causal_dqn(df, state='s', action='a', reward='r',
    ...                     next_state='s_next', gamma_bound=0.1, n_iter=50)
    >>> isinstance(res, sp.CausalDQNResult)
    True
    >>> res.q_table.shape
    (3, 2)
    >>> res.gamma_bound
    0.1
    """

    q_table: np.ndarray  # (n_states, n_actions)
    policy: np.ndarray  # (n_states,)
    gamma_bound: float
    n_iter: int
    final_bellman_error: float

    def summary(self) -> str:
        return (
            "Tabular Q-learning (discount shrunk by 1 - gamma)\n"
            "=" * 42 + "\n"
            f"  States × Actions : {self.q_table.shape}\n"
            f"  Gamma (shrinkage) : {self.gamma_bound:.3f}\n"
            f"  Iterations        : {self.n_iter}\n"
            f"  Final Bellman err : {self.final_bellman_error:.4f}\n"
        )


def causal_dqn(
    data: pd.DataFrame,
    state: str,
    action: str,
    reward: str,
    next_state: str,
    gamma_bound: float = 0.1,
    discount: float = 0.95,
    n_iter: int = 100,
    lr: float = 0.05,
    seed: int = 0,
) -> CausalDQNResult:
    """
    Tabular Q-learning on logged transitions, with a shrunken discount.

    This is damped value iteration on the empirical transition and reward
    tables of the log. It is not the confounding-robust deep Q-learning of
    Li, Zhang and Bareinboim (2025), which replaces the Bellman target by a
    worst-case lower bound. The only use of ``gamma_bound`` is to multiply
    the discount factor by ``1 - gamma_bound``.

    The values and the policy are therefore as confounded as the log. If the
    logged action depends on something that also moves the reward and is not
    in ``state``, the table is biased for every ``gamma_bound``. In a
    one-state problem ``gamma_bound`` does not change the converged policy.

    Parameters
    ----------
    data : pd.DataFrame
        One row per transition (s, a, r, s').
    state, action, reward, next_state : str
        Column names. State and action must be discrete (ints).
    gamma_bound : float in [0, 1], default 0.1
        The discount factor in the Bellman target is
        ``discount * (1 - gamma_bound)``. Larger values make the policy
        more short-sighted; at 1 it is the action with the best mean
        reward in each state. It is not a bound on confounding.
    discount : float, default 0.95
    n_iter : int
        Number of synchronous sweeps over the logged transitions.
    lr : float
        Step size. Every sweep moves each (state, action) cell by ``lr``
        times the mean temporal-difference error of its transitions, so
        ``lr = 1`` is value iteration on the empirical MDP and the table
        converges to that MDP's optimal action values at the discount
        ``discount * (1 - gamma_bound)``. The default ``lr = 0.05`` with
        ``n_iter = 100`` stops short of convergence (the table is within
        about ``0.95 ** 100 = 0.6%`` of the fixed point for a one-step
        problem, further for long horizons); raise ``n_iter`` for the
        converged values.
    seed : int
        Unused. The update is deterministic, so every value gives the same
        result.

    Returns
    -------
    CausalDQNResult

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> s = rng.integers(0, 3, size=n)
    >>> a = rng.integers(0, 2, size=n)
    >>> r = (a == s % 2).astype(float) + rng.normal(0, 0.1, size=n)
    >>> s_next = rng.integers(0, 3, size=n)
    >>> df = pd.DataFrame({'s': s, 'a': a, 'r': r, 's_next': s_next})
    >>> res = sp.causal_dqn(df, state='s', action='a', reward='r',
    ...                     next_state='s_next', gamma_bound=0.1, n_iter=50)
    >>> res.q_table.shape
    (3, 2)
    >>> len(res.policy)
    3
    >>> res.n_iter
    50

    References
    ----------
    Related work, not implemented here: Li, Zhang and Bareinboim (2025),
    arXiv:2510.21110. [@li2025confounding]
    """
    if not 0 <= gamma_bound <= 1:
        raise ValueError(f"gamma_bound must be in [0, 1]; got {gamma_bound}.")
    df = data[[state, action, reward, next_state]].dropna().reset_index(drop=True)
    S = df[state].astype(int).to_numpy()
    A = df[action].astype(int).to_numpy()
    R = df[reward].to_numpy(float)
    Sp = df[next_state].astype(int).to_numpy()

    n_states = int(max(S.max(), Sp.max()) + 1)
    n_actions = int(A.max() + 1)

    # Each (state, action) cell moves by the *mean* temporal-difference
    # error of its logged transitions. Through 1.60.0 the update was
    # ``Q[S, A] = Q[S, A] + lr * td``; NumPy keeps one write per repeated
    # index, so only the last logged transition of every cell entered the
    # table and the result changed with the row order. With ``lr = 1`` the
    # mean update is value iteration on the empirical MDP (cell-mean
    # rewards, empirical transition frequencies) at the discount
    # ``discount * (1 - gamma_bound)``; a smaller ``lr`` damps the same
    # iteration and has the same fixed point.
    cell = S * n_actions + A
    n_cells = n_states * n_actions
    counts = np.bincount(cell, minlength=n_cells)
    visited = (counts > 0).reshape(n_states, n_actions)
    denom = np.maximum(counts, 1)
    shrink = discount * (1 - gamma_bound)

    def _best_logged(q: np.ndarray) -> np.ndarray:
        """Per state, the largest Q over the actions the log contains; an
        action that was never tried has no estimate and must not win by
        its initial value 0. A state with no logged action is worth 0."""
        best = np.where(visited, q, -np.inf).max(axis=1)
        return np.asarray(np.where(np.isfinite(best), best, 0.0))

    Q = np.zeros((n_states, n_actions))
    final_err = 0.0
    for it in range(n_iter):
        # Bellman update with the shrunken discount
        target = R + shrink * _best_logged(Q)[Sp]
        td = target - Q[S, A]
        mean_td = np.bincount(cell, weights=td, minlength=n_cells) / denom
        Q = Q + lr * mean_td.reshape(n_states, n_actions)
        final_err = float(np.mean(td**2))

    policy = np.where(visited, Q, -np.inf).argmax(axis=1)
    _result = CausalDQNResult(
        q_table=Q,
        policy=policy,
        gamma_bound=gamma_bound,
        n_iter=n_iter,
        final_bellman_error=final_err,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.causal_rl.causal_dqn",
            params={
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "gamma_bound": gamma_bound,
                "discount": discount,
                "n_iter": n_iter,
                "lr": lr,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
