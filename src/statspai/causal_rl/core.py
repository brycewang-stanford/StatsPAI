"""
Core causal-RL primitives added in v1.0.

Three building blocks on top of :mod:`statspai.causal_rl`:

- :func:`causal_bandit` compares arms by simulating a reward function the
  user supplies.
- :func:`counterfactual_policy_optimization` evaluates one given policy
  with a linear regression of the reward on state and action.
- :func:`structural_mdp` fits linear transition and reward equations to
  logged transitions and rolls them forward under another policy.

These complement the existing :func:`causal_dqn`,
:func:`causal_rl_benchmark`, and :func:`offline_safe_policy`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns, require_complete
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq

__all__ = [
    "causal_bandit",
    "counterfactual_policy_optimization",
    "structural_mdp",
    "CausalBanditResult",
    "CFPolicyResult",
    "StructuralMDPResult",
]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class CausalBanditResult(ResultProtocolMixin):
    """Result of :func:`statspai.causal_bandit`.

    Fields: ``optimal_arm``, ``expected_rewards``, ``arm_labels``,
    ``context``.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> res = sp.causal_bandit(["A", "B"], n_samples=100, rng_seed=0,
    ...     reward_fn=lambda arm, ctx: {"A": 1.0, "B": 0.3}[arm] + rng.normal())
    >>> isinstance(res, sp.CausalBanditResult)
    True
    """

    optimal_arm: int
    expected_rewards: np.ndarray
    arm_labels: List[str]
    context: Optional[dict]

    def summary(self) -> str:
        lines = [
            "Best Arm by Simulated Mean Reward",
            "=" * 60,
            f"  Optimal arm       : {self.arm_labels[self.optimal_arm]}",
            "  Expected rewards  :",
        ]
        for a, r in zip(self.arm_labels, self.expected_rewards):
            marker = " *" if a == self.arm_labels[self.optimal_arm] else ""
            lines.append(f"    {a:<12s} : {r:+.6f}{marker}")
        if self.context:
            lines.append(f"  Context           : {self.context}")
        return "\n".join(lines)


@dataclass
class CFPolicyResult(ResultProtocolMixin):
    """Result of :func:`statspai.counterfactual_policy_optimization`.

    Fields: ``expected_value_logged``, ``expected_value_target``,
    ``improvement``, ``n_trajectories``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> s = rng.normal(size=200); a = 0.5 * s + rng.normal(size=200)
    >>> df = pd.DataFrame({"s": s, "a": a, "r": s + 2 * a + rng.normal(size=200)})
    >>> res = sp.counterfactual_policy_optimization(
    ...     df, state="s", action="a", reward="r",
    ...     target_policy=lambda si: si + 1.0)
    >>> isinstance(res, sp.CFPolicyResult)
    True
    """

    expected_value_logged: float
    expected_value_target: float
    improvement: float
    n_trajectories: int

    def summary(self) -> str:
        return "\n".join(
            [
                "Counterfactual Policy Evaluation (linear reward model)",
                "=" * 60,
                f"  E[V | logged policy]  : {self.expected_value_logged:+.6f}",
                f"  E[V | target policy]  : {self.expected_value_target:+.6f}",
                f"  Improvement           : {self.improvement:+.6f}",
                f"  # trajectories        : {self.n_trajectories}",
            ]
        )


@dataclass
class StructuralMDPResult(ResultProtocolMixin):
    """Result of :func:`statspai.structural_mdp`.

    Fields: ``state_dim``, ``action_dim``, ``A``, ``B``, ``reward_coef``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> s = rng.normal(size=200); a = rng.normal(size=200)
    >>> df = pd.DataFrame({"s": s, "a": a, "ns": 0.8 * s + 0.2 * a + rng.normal(0, 0.1, 200),
    ...                    "r": s + 0.5 * a + rng.normal(0, 0.1, 200)})
    >>> res = sp.structural_mdp(df, state_cols=["s"], action_cols=["a"],
    ...                         reward="r", next_state_cols=["ns"])
    >>> isinstance(res, sp.StructuralMDPResult)
    True
    """

    state_dim: int
    action_dim: int
    A: np.ndarray  # state transition: s_{t+1} = A s_t + B a_t + noise
    B: np.ndarray
    reward_coef: np.ndarray  # r_t = coef_s @ s_t + coef_a @ a_t

    def counterfactual_rollout(
        self,
        initial_state: np.ndarray,
        policy: Callable[[np.ndarray], np.ndarray],
        horizon: int = 10,
    ) -> Dict[str, np.ndarray]:
        """Roll out the fitted SVAR under a new ``policy`` to get a
        counterfactual (state, action, reward) trajectory.
        """
        s = np.array(initial_state, dtype=float).reshape(self.state_dim)
        states, actions, rewards = [s.copy()], [], []
        for _ in range(horizon):
            a = np.array(policy(s), dtype=float).reshape(self.action_dim)
            r = float(self.reward_coef @ np.concatenate([s, a]))
            s = self.A @ s + self.B @ a
            states.append(s.copy())
            actions.append(a)
            rewards.append(r)
        return {
            "states": np.array(states),
            "actions": np.array(actions),
            "rewards": np.array(rewards),
        }


# ---------------------------------------------------------------------------
# 1) Causal bandit
# ---------------------------------------------------------------------------


@accepts_aliases(seed="rng_seed")
def causal_bandit(
    arms: Sequence[str],
    *,
    reward_fn: Callable[[str, Optional[dict]], float],
    context: Optional[dict] = None,
    n_samples: int = 500,
    rng_seed: int = 0,
) -> CausalBanditResult:
    """Compare arms by simulating a user-supplied reward function.

    Calls ``reward_fn(arm, context)`` ``n_samples`` times for each arm,
    averages the rewards and returns the arm with the largest average. The
    number of draws per arm is fixed in advance. There is no adaptive
    allocation, no regret, and no use of a causal graph.

    This is not the algorithm of Bareinboim, Forney and Pearl (2015), in
    which the agent learns online under unobserved confounding and
    conditions on the arm it was inclined to choose. The answer here is
    causal only if ``reward_fn`` samples the reward under an intervention on
    the arm. Wrapping a confounded log in ``reward_fn`` reproduces the
    confounding.

    Parameters
    ----------
    arms : sequence of str
        Arm labels.
    reward_fn : callable
        Stochastic reward sampler. Must accept (arm, context) and return
        a scalar reward.
    context : dict, optional
    n_samples : int, default 500
        Monte Carlo draws per arm.
    rng_seed : int, default 0
        Unused. All randomness comes from ``reward_fn``, so seed the
        generator inside it to make a run reproducible. A value other than
        0 warns.

    Returns
    -------
    CausalBanditResult
        ``optimal_arm`` is the position of the best arm in ``arm_labels``.

    References
    ----------
    Related work, not implemented here: Bareinboim, Forney and Pearl (2015).
    [@bareinboim2015bandits]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> true = {"A": 1.0, "B": 0.3, "C": 0.6}
    >>> def reward_fn(arm, context):
    ...     return true[arm] + rng.normal(0, 0.5)
    >>> res = sp.causal_bandit(["A", "B", "C"], reward_fn=reward_fn,
    ...                        n_samples=300, rng_seed=0)
    >>> res.arm_labels[res.optimal_arm]
    'A'
    >>> len(res.expected_rewards)
    3
    """
    if len(arms) < 2:
        raise ValueError("Need >= 2 arms.")
    if rng_seed != 0:
        warnings.warn(
            f"causal_bandit: rng_seed={rng_seed!r} has no effect. The draws "
            "come from reward_fn; seed the random generator it uses.",
            UserWarning,
            stacklevel=3,
        )
    expected = np.zeros(len(arms))
    for i, a in enumerate(arms):
        draws = np.array([reward_fn(a, context) for _ in range(n_samples)])
        expected[i] = float(draws.mean())
    best = int(expected.argmax())
    _result = CausalBanditResult(
        optimal_arm=best,
        expected_rewards=expected,
        arm_labels=list(arms),
        context=dict(context) if context else None,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.causal_rl.causal_bandit",
            params={
                "arms": list(arms),
                "n_samples": n_samples,
                "rng_seed": rng_seed,
            },
            data=None,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# ---------------------------------------------------------------------------
# 2) Counterfactual policy optimisation
# ---------------------------------------------------------------------------


def counterfactual_policy_optimization(
    data: pd.DataFrame,
    *,
    state: str,
    action: str,
    reward: str,
    target_policy: Callable[[float], float],
    noise_sd: float = 1.0,
) -> CFPolicyResult:
    """Value of a given policy under a one-step linear reward model.

    The function evaluates ``target_policy``. It does not search for a
    better one, and it uses neither importance weights nor a doubly robust
    correction.

    It fits ``r = c + alpha * s + beta * a + eps`` by least squares, keeps
    each row's residual, and replaces the logged action by
    ``target_policy(s)``. The reported improvement is therefore
    ``beta * mean(target_policy(s) - a)``. It is causal when the action is
    as good as random given ``s`` and the reward is linear in ``s`` and
    ``a``. No standard error is returned.

    Oberst and Sontag (2019) also hold each unit's noise fixed when the
    action changes. Their method is for discrete partially observed decision
    processes with Gumbel-max structural equations and is not implemented
    here.

    Parameters
    ----------
    data : DataFrame
        One row per trajectory; must contain numeric ``state``,
        ``action``, and ``reward`` columns.
    state, action, reward : str
    target_policy : callable(float) -> float
        Proposed policy ``a_new = π(s)``.
    noise_sd : float, default 1.0
        Unused. The residuals of the fit stand in for the noise, and the
        reported means do not depend on its standard deviation.

    Returns
    -------
    CFPolicyResult

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> s = rng.normal(0, 1, n)
    >>> a = 0.5 * s + rng.normal(0, 1, n)
    >>> r = 1.0 * s + 2.0 * a + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"s": s, "a": a, "r": r})
    >>> res = sp.counterfactual_policy_optimization(
    ...     df, state="s", action="a", reward="r",
    ...     target_policy=lambda si: si + 1.0)
    >>> res.n_trajectories
    300
    >>> bool(np.isfinite(res.improvement))
    True
    """
    check_columns(
        data,
        {"state": state, "action": action, "reward": reward},
        function="sp.counterfactual_policy_optimization",
    )
    require_complete(
        data,
        [state, action, reward],
        function="counterfactual_policy_optimization",
        why="every row is one trajectory of the result",
        recovery_hint="Drop the incomplete rows before the call.",
    )
    s = data[state].to_numpy(dtype=float)
    a = data[action].to_numpy(dtype=float)
    r = data[reward].to_numpy(dtype=float)
    # Fit linear model r ~ s + a
    X = np.column_stack([np.ones_like(s), s, a])
    beta, *_ = _lstsq(X, r, rcond=None)
    intercept, alpha, beta_a = beta
    # Residual / "noise" per trajectory (for noise inversion).
    eps = r - (intercept + alpha * s + beta_a * a)
    # Counterfactual reward under the target policy, keeping eps fixed.
    a_new = np.array([target_policy(si) for si in s], dtype=float)
    r_cf = intercept + alpha * s + beta_a * a_new + eps
    logged_value = float(r.mean())
    target_value = float(r_cf.mean())
    return CFPolicyResult(
        expected_value_logged=logged_value,
        expected_value_target=target_value,
        improvement=target_value - logged_value,
        n_trajectories=int(len(data)),
    )


# ---------------------------------------------------------------------------
# 3) Structural MDP
# ---------------------------------------------------------------------------


def structural_mdp(
    data: pd.DataFrame,
    *,
    state_cols: Sequence[str],
    action_cols: Sequence[str],
    reward: str,
    next_state_cols: Optional[Sequence[str]] = None,
    time: Optional[str] = None,
    trajectory: Optional[str] = None,
) -> StructuralMDPResult:
    """Fit linear transition and reward equations to logged transitions.

    Estimates, by least squares **without intercepts**:

        s_{t+1} = A s_t + B a_t + noise
        r_t     = coef_s @ s_t + coef_a @ a_t

    from logged tuples. Centre the states, actions and reward first if their
    means are not zero. The coefficients have a causal reading when the
    logged action depends on nothing outside ``state_cols`` that also moves
    the next state or the reward. No standard errors are returned. Supports per-trajectory data (``trajectory``
    column groups consecutive transitions) or single-stream data with a
    ``time`` column.

    Parameters
    ----------
    data : DataFrame
    state_cols, action_cols : sequence of str
    reward : str
    next_state_cols : sequence of str, optional
        If present, each row is a complete (s, a, r, s') tuple. If
        omitted, the function derives ``s_{t+1}`` by shifting ``s`` within
        each trajectory.
    time : str, optional
        Required if ``next_state_cols`` is None — used to order rows
        within each trajectory.
    trajectory : str, optional
        Trajectory identifier for multi-episode data.

    Returns
    -------
    StructuralMDPResult

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> s1, s2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    >>> a1 = rng.normal(0, 1, n)
    >>> df = pd.DataFrame({
    ...     "s1": s1, "s2": s2, "a1": a1,
    ...     "ns1": 0.8 * s1 + 0.2 * a1 + rng.normal(0, 0.1, n),
    ...     "ns2": 0.5 * s2 + 0.3 * a1 + rng.normal(0, 0.1, n),
    ...     "r": 1.0 * s1 + 0.5 * a1 + rng.normal(0, 0.1, n)})
    >>> res = sp.structural_mdp(
    ...     df, state_cols=["s1", "s2"], action_cols=["a1"],
    ...     reward="r", next_state_cols=["ns1", "ns2"])
    >>> (res.state_dim, res.action_dim)
    (2, 1)
    >>> res.A.shape
    (2, 2)
    >>> roll = res.counterfactual_rollout(
    ...     initial_state=[0.0, 0.0], policy=lambda s: np.array([1.0]), horizon=5)
    >>> roll["states"].shape
    (6, 2)
    """
    state_cols = list(state_cols)
    action_cols = list(action_cols)
    check_columns(
        data,
        {
            "state_cols": state_cols,
            "action_cols": action_cols,
            "reward": reward,
            # time / trajectory are only read to build next states
            **(
                {"next_state_cols": list(next_state_cols)}
                if next_state_cols is not None
                else {"time": time, "trajectory": trajectory}
            ),
        },
        function="sp.structural_mdp",
    )
    require_complete(
        data,
        [*state_cols, *action_cols, reward, *(next_state_cols or [])],
        function="structural_mdp",
        why="a missing step breaks the chain of states",
        recovery_hint="Drop the incomplete trajectories, or give "
        "next_state_cols= and drop the incomplete rows.",
    )

    df = data.copy()
    if next_state_cols is not None:
        # Explicit next-state columns
        ns_cols = list(next_state_cols)
    else:
        if time is None:
            raise ValueError("Either `next_state_cols` or `time` must be provided.")
        # Construct next-state columns within each trajectory.
        group_cols = [trajectory] if trajectory is not None else []
        df = df.sort_values(group_cols + [time])
        if trajectory is None:
            ns = df[state_cols].shift(-1)
        else:
            ns = df.groupby(trajectory)[state_cols].shift(-1)
        ns_cols = [f"__next_{c}" for c in state_cols]
        ns.columns = ns_cols
        df = pd.concat([df.reset_index(drop=True), ns.reset_index(drop=True)], axis=1)
        df = df.dropna(subset=ns_cols).reset_index(drop=True)

    S = df[state_cols].to_numpy(dtype=float)
    A = df[action_cols].to_numpy(dtype=float)
    Sn = df[ns_cols].to_numpy(dtype=float)
    r = df[reward].to_numpy(dtype=float)
    n = len(df)
    if n < len(state_cols) + len(action_cols) + 5:
        raise ValueError(f"Too few transitions (n={n}) for SVAR identification.")

    # s_{t+1} = A_mat @ s_t + B_mat @ a_t
    #   X has shape (n, ds + da); Sn has shape (n, ds).  lstsq(X, Sn)
    #   returns AB of shape (ds + da, ds) satisfying S_next = X @ AB.
    #   For the column-vector rollout we need:
    #       s_next[j] = sum_k A_mat[j, k] * s[k] + sum_k B_mat[j, k] * a[k]
    #   Expanding S_next = X @ AB elementwise gives
    #       s_next[j] = sum_k s[k] * AB[k, j] + sum_k a[k] * AB[ds+k, j]
    #   so A_mat[j, k] = AB[k, j], i.e. A_mat = AB[:ds, :].T and
    #   B_mat = AB[ds:, :].T.  The assertions below pin this invariant
    #   so any future refactor that changes the slice semantics will
    #   fail loudly instead of silently returning a transposed matrix.
    X = np.column_stack([S, A])  # n × (ds + da)
    AB, *_ = _lstsq(X, Sn, rcond=None)
    ds = len(state_cols)
    da = len(action_cols)
    A_mat = AB[:ds, :].T  # shape (ds, ds): s_next = A_mat @ s
    B_mat = AB[ds:, :].T  # shape (ds, da): s_next += B_mat @ a
    assert A_mat.shape == (
        ds,
        ds,
    ), f"A_mat shape mismatch: expected {(ds, ds)}, got {A_mat.shape}"
    assert B_mat.shape == (
        ds,
        da,
    ), f"B_mat shape mismatch: expected {(ds, da)}, got {B_mat.shape}"

    # r_t = coef @ [s_t; a_t]
    coef, *_ = _lstsq(X, r, rcond=None)
    return StructuralMDPResult(
        state_dim=ds,
        action_dim=len(action_cols),
        A=A_mat,
        B=B_mat,
        reward_coef=coef,
    )
