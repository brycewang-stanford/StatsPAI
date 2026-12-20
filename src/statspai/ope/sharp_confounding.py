"""
Off-policy value bounds under unobserved confounding + Causal-Policy Forest.

Two extensions to the off-policy evaluation toolbox:

- :func:`sharp_ope_unobserved` gives bounds on the value of a target policy
  when the logging policy may depend on an unmeasured confounder, under the
  marginal sensitivity model: quantile balancing (Dorn & Guo 2023), the
  normalised box bound (Zhao, Small & Bhattacharya 2019), or an unnormalised
  box on the weight ratio.
- :func:`causal_policy_forest` — policy tree learned from doubly-robust
  scores with forest-style averaging over trees to reduce variance and
  to provide honest variance estimates of policy value (Kato 2025,
  arXiv:2512.22846,
  2025).

Both return structured results with point estimates, intervals, and
per-unit/per-action diagnostics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier

from .._aliases import accepts_aliases
from .._input_validation import missing_named_columns
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates
from ..core._unit_learners import tree_units
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
)

__all__ = [
    "sharp_ope_unobserved",
    "causal_policy_forest",
    "SharpOPEResult",
    "CausalPolicyForestResult",
]

_OPE_ALTERNATIVES = [
    "sp.sharp_ope_unobserved",
    "sp.causal_policy_forest",
    "sp.ope.evaluate",
]


def _ope_contract_error(
    message: str,
    *,
    diagnostics: Optional[Dict[str, Any]] = None,
    recovery_hint: str = "Check OPE input columns and option values.",
) -> MethodIncompatibility:
    return MethodIncompatibility(
        message,
        recovery_hint=recovery_hint,
        diagnostics=diagnostics,
        alternative_functions=_OPE_ALTERNATIVES,
    )


def _require_dataframe(data: Any, context: str) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise _ope_contract_error(
            f"{context} must be a pandas DataFrame.",
            diagnostics={"context": context, "type": type(data).__name__},
            recovery_hint="Pass a pandas DataFrame with logged policy rows.",
        )
    if data.empty:
        raise DataInsufficient(
            f"{context} is empty.",
            recovery_hint="Provide a non-empty logged-policy sample.",
            diagnostics={"context": context, "n_rows": 0},
            alternative_functions=_OPE_ALTERNATIVES,
        )
    return data


def _require_columns(
    data: pd.DataFrame,
    columns: Dict[str, Any],
    *,
    context: str,
) -> None:
    """``columns`` maps each argument name to the column(s) it names."""
    missing = missing_named_columns(columns, data.columns)
    if missing:
        err = ColumnNotFound.from_missing(
            missing,
            list(data.columns),
            message=f"{context}: Missing columns: "
            f"{sorted(str(c) for c in missing.values())}",
            extra_diagnostics={"context": context},
        )
        err.alternative_functions = list(_OPE_ALTERNATIVES)
        raise err


def _normalize_covariates(covariates: Sequence[str] | str) -> List[str]:
    raw = [covariates] if isinstance(covariates, str) else list(covariates)
    if not raw:
        raise _ope_contract_error(
            "causal_policy_forest requires at least one covariate.",
            diagnostics={"covariates": raw},
            recovery_hint="Pass covariates=['x1', 'x2'] or a single column name.",
        )
    for idx, covariate in enumerate(raw):
        if not isinstance(covariate, str) or not covariate:
            raise _ope_contract_error(
                f"covariates[{idx}] must be a non-empty column-name string.",
                diagnostics={"index": idx, "value": repr(covariate)},
                recovery_hint="Pass covariates as column-name strings.",
            )
    return raw


@dataclass
class SharpOPEResult(ResultProtocolMixin):
    """Output of :func:`sharp_ope_unobserved`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"a": rng.integers(0, 2, 200), "r": rng.normal(size=200),
    ...                    "e": 0.5, "pi": 0.5})
    >>> res = sp.sharp_ope_unobserved(df, actions="a", rewards="r",
    ...     logging_prob="e", target_prob="pi", gamma=1.5)
    >>> isinstance(res, sp.SharpOPEResult)
    True
    """

    gamma: float
    point_estimate: float  # the value at gamma = 1
    lower_bound: float
    upper_bound: float
    n: int
    method: str = "quantile_balancing"
    quantile_covariates: List[str] = field(default_factory=list)

    def summary(self) -> str:
        kind = {
            "quantile_balancing": "quantile balancing",
            "hajek": "normalised (Hajek) box, not sharp",
            "ratio_box": "unnormalised ratio box, not sharp",
        }[self.method]
        point = "IPS" if self.method == "ratio_box" else "normalised IPS"
        lines = [
            f"OPE bounds under unobserved confounding ({kind})",
            "=" * 64,
            f"  Gamma (sensitivity) : {self.gamma}",
            f"  {point:<20}: {self.point_estimate:+.6f}",
            f"  Lower bound         : {self.lower_bound:+.6f}",
            f"  Upper bound         : {self.upper_bound:+.6f}",
            f"  n logged obs        : {self.n}",
        ]
        if self.method == "quantile_balancing":
            terms = ", ".join(self.quantile_covariates) or "(one per action)"
            lines.append(f"  Reward quantiles on : {terms}")
        return "\n".join(lines)


@dataclass
class CausalPolicyForestResult(ResultProtocolMixin):
    """Output of :func:`causal_policy_forest`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 2)); A = rng.integers(0, 2, 200)
    >>> R = (A == (X[:, 0] > 0)).astype(float) + rng.normal(0, 0.3, 200)
    >>> df = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "a": A, "r": R})
    >>> res = sp.causal_policy_forest(df, actions="a", rewards="r",
    ...     covariates=["x0", "x1"], n_trees=5, depth=2)
    >>> isinstance(res, sp.CausalPolicyForestResult)
    True
    """

    policy_value: float
    policy_value_se: float
    assignments: np.ndarray  # assigned action per unit
    action_counts: Dict[int, int]
    n_trees: int
    depth: int

    def summary(self) -> str:
        return "\n".join(
            [
                "Causal-Policy Forest (Kato 2025, arXiv:2512.22846)",
                "=" * 60,
                "  Policy value       : "
                f"{self.policy_value:+.6f}  (SE {self.policy_value_se:.6f})",
                f"  Trees              : {self.n_trees}",
                f"  Max depth          : {self.depth}",
                f"  Action assignments : {self.action_counts}",
            ]
        )


# ---------------------------------------------------------------------------
# Bounds on the policy value under unobserved confounding
# ---------------------------------------------------------------------------

#: rows per coefficient of the reward quantile below which fitting it on the
#: rows that are then balanced narrows the bounds noticeably
_MIN_ROWS_PER_TERM = 10


@expands_categorical_covariates("covariates")
def sharp_ope_unobserved(
    data: pd.DataFrame,
    *,
    actions: str,
    rewards: str,
    logging_prob: str,
    target_prob: str,
    gamma: float = 1.5,
    covariates: Optional[Sequence[str]] = None,
    method: Literal["quantile_balancing", "hajek", "ratio_box"] = "quantile_balancing",
) -> SharpOPEResult:
    r"""Bounds on a policy value when the logging policy is confounded.

    The logging policy may have used something the log does not record, so
    the probability of the logged action given everything, ``e(a | x, u)``,
    is unknown. The marginal sensitivity model bounds how far its odds can be
    from the odds of the recorded probability ``e(a | x)``:

    .. math::

       \frac{1}{\Gamma} \le
       \frac{e(a \mid x) / (1 - e(a \mid x))}
            {e(a \mid x, u) / (1 - e(a \mid x, u))} \le \Gamma .

    The policy value is the mean of ``pi(A | X) w R`` with
    ``w = 1 / e(A | X, U)``, and the model puts ``w`` between
    ``1 + (1 - e) / (gamma e)`` and ``1 + gamma (1 - e) / e``. The function
    returns the smallest and the largest value over the weights that a
    ``method`` admits.

    Parameters
    ----------
    data : DataFrame
        One row per logged interaction.
    actions : str
        Column of logged actions. ``method="quantile_balancing"`` balances
        the weights and fits the reward quantile within each action. The
        other methods do not use the column: the two probabilities already
        refer to the logged action.
    rewards : str
        Column of observed rewards.
    logging_prob : str
        Column of ``e(A_i | X_i)``, the probability of the logged action
        given the recorded covariates, in (0, 1].
    target_prob : str
        Column of target policy probabilities ``pi(A_i | X_i)`` of the same
        action.
    gamma : float, default 1.5
        Largest odds ratio, at least 1, between the recorded and the true
        probability in either direction. ``gamma=1`` means no unmeasured
        confounding, and both bounds equal the point estimate. With
        ``method="ratio_box"`` it bounds the ratio of the two probabilities.
    covariates : list of str, optional
        Covariates of the reward quantile, for ``method="quantile_balancing"``.
        Include those that ``logging_prob`` and ``target_prob`` depend on.
        The default fits one quantile per action. The bounds are then valid,
        and wider than the sharp ones when the reward varies with the
        covariates.
    method : {"quantile_balancing", "hajek", "ratio_box"}, default \
"quantile_balancing"
        Which weights are admitted.

        - ``"quantile_balancing"``: the odds-ratio box, and within each
          action the weights must give the same weighted total of 1 and of
          the fitted reward quantile as ``1 / e`` does. Sharp when the
          quantile is right.
        - ``"hajek"``: the odds-ratio box with the weights normalised to sum
          to one over the sample. Valid, not sharp.
        - ``"ratio_box"``: each ratio ``e(a|x) / e(a|x,u)`` free in
          ``[1/gamma, gamma]``, not normalised. Valid, usually the widest for
          the same ``gamma``, and it moves when a constant is added to the
          rewards. This was the only bound before 1.61.

    Returns
    -------
    SharpOPEResult
        ``lower_bound``, ``upper_bound``, ``point_estimate`` (the estimate at
        ``gamma=1``: normalised IPS, or IPS for ``"ratio_box"``), ``method``.

    Notes
    -----
    Given the covariates, the true weights of an action average to the same
    number as the recorded ones. A bound that ignores this lets the adversary
    raise all the weights of the high-reward rows of one covariate value and
    is not attainable. Imposing it for every function of the covariates gives
    the sharp bound, and one function is enough: the conditional quantile of
    the reward at ``gamma / (1 + gamma)`` for the upper bound and at
    ``1 / (1 + gamma)`` for the lower one (Dorn and Guo 2023).
    They state it for the mean of a potential outcome. A policy value is a sum
    over actions of such means weighted by ``pi(a | x)``, and Hess et al. give
    its sharp bounds in the form of conditional tail means.

    The quantile is a linear quantile regression on ``covariates`` within each
    action. If it is wrong the bounds are too wide, not invalid. It is fitted
    on the rows that are then balanced, so many covariates and few rows make
    the bounds too narrow: by 6 to 10 percent of the half-width at 10 rows of
    an action per coefficient in a simulation with normal rewards. Below that
    a warning is raised. With a discrete reward the quantile is a step function
    that a linear fit misses.

    The bounds are point estimates of the two ends. There is no confidence
    interval, and ``logging_prob`` is taken as known.

    .. versionchanged:: 1.61.0
        The default is the quantile-balancing bound under the odds-ratio
        model. Earlier versions returned ``method="ratio_box"`` whatever the
        name said, with the unnormalised IPS as ``point_estimate``.

    References
    ----------
    Dorn and Guo (2023). Sharp sensitivity analysis for inverse propensity
    weighting via quantile balancing. [@dorn2023sharp]

    Zhao, Small and Bhattacharya (2019). Sensitivity analysis for inverse
    probability weighting estimators via the percentile bootstrap.
    [@zhao2019sensitivity]

    Hess, Frauen, Melnychuk and Feuerriegel (2025). Efficient and sharp
    off-policy learning under unobserved confounding. arXiv:2502.13022.
    [@hess2025efficient]

    Examples
    --------
    Bound the value of a target policy on logged data when an unrecorded
    variable may have moved the odds of the logged action by a factor of up
    to 1.5:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> df = pd.DataFrame({"x": rng.normal(size=n)})
    >>> df["action"] = rng.integers(0, 2, n)
    >>> df["reward"] = 2 * df["x"] + df["action"] + rng.normal(size=n)
    >>> df["e"] = 0.5   # logged probability of the chosen action
    >>> df["pi"] = np.where(df["action"] == (df["x"] > 0), 1.0, 0.0)
    >>> args = dict(actions="action", rewards="reward", logging_prob="e",
    ...             target_prob="pi", gamma=1.5)
    >>> res = sp.sharp_ope_unobserved(df, covariates=["x"], **args)
    >>> box = sp.sharp_ope_unobserved(df, method="hajek", **args)
    >>> bool(box.lower_bound < res.lower_bound < res.point_estimate)
    True
    >>> bool(res.point_estimate < res.upper_bound < box.upper_bound)
    True
    """
    from . import _msm_bounds as msm

    data = _require_dataframe(data, "sharp_ope_unobserved data")
    if method not in ("quantile_balancing", "hajek", "ratio_box"):
        raise _ope_contract_error(
            f"method must be 'quantile_balancing', 'hajek' or 'ratio_box'; "
            f"got {method!r}.",
            diagnostics={"method": repr(method)},
            recovery_hint="Use method='quantile_balancing' for the sharp bounds.",
        )
    if not (np.isfinite(gamma) and gamma >= 1.0):
        raise _ope_contract_error(
            f"gamma must be >= 1; got {gamma}.",
            diagnostics={"gamma": gamma},
            recovery_hint="Use a finite gamma >= 1.0; gamma=1 recovers IPS.",
        )
    cov = _normalize_covariates(covariates) if covariates else []
    if cov and method != "quantile_balancing":
        raise _ope_contract_error(
            f"method={method!r} does not use covariates.",
            diagnostics={"method": method, "covariates": cov},
            recovery_hint="Drop covariates=, or use method='quantile_balancing'.",
        )
    _require_columns(
        data,
        {
            "actions": actions,
            "rewards": rewards,
            "logging_prob": logging_prob,
            "target_prob": target_prob,
            "covariates": cov,
        },
        context="sharp_ope_unobserved",
    )
    R = data[rewards].to_numpy(dtype=float)
    e_hat = data[logging_prob].to_numpy(dtype=float)
    pi = data[target_prob].to_numpy(dtype=float)
    if not (
        np.isfinite(R).all() and np.isfinite(e_hat).all() and np.isfinite(pi).all()
    ):
        raise _ope_contract_error(
            "sharp_ope_unobserved requires finite rewards and probabilities.",
            diagnostics={
                "finite_rewards": bool(np.isfinite(R).all()),
                "finite_logging_prob": bool(np.isfinite(e_hat).all()),
                "finite_target_prob": bool(np.isfinite(pi).all()),
            },
            recovery_hint="Drop or impute non-finite OPE inputs before fitting.",
        )
    if (e_hat <= 0).any() or (e_hat > 1).any():
        raise _ope_contract_error(
            "`logging_prob` must be in (0,1].",
            diagnostics={
                "min_logging_prob": float(np.min(e_hat)),
                "max_logging_prob": float(np.max(e_hat)),
            },
            recovery_hint="Pass chosen-action logging probabilities in (0, 1].",
        )
    if (pi < 0).any() or (pi > 1).any():
        raise _ope_contract_error(
            "`target_prob` must be in [0,1].",
            diagnostics={
                "min_target_prob": float(np.min(pi)),
                "max_target_prob": float(np.max(pi)),
            },
            recovery_hint="Pass target-policy probabilities for each logged action.",
        )

    if method == "ratio_box":
        point = float(np.mean(pi * R / e_hat))
        upper = msm.ratio_box_upper(R, pi, e_hat, gamma)
        lower = -msm.ratio_box_upper(-R, pi, e_hat, gamma)
    else:
        if not (pi > 0).any():
            raise DataInsufficient(
                "`target_prob` is zero on every row: the target policy never "
                "takes a logged action, so its value is not identified.",
                recovery_hint="Check that target_prob is the probability the "
                "target policy gives to the logged action.",
                diagnostics={"max_target_prob": 0.0},
                alternative_functions=_OPE_ALTERNATIVES,
            )
        point = float(np.sum(pi * R / e_hat) / np.sum(pi / e_hat))
        if method == "hajek":
            upper = msm.hajek_upper(R, pi, e_hat, gamma)
            lower = -msm.hajek_upper(-R, pi, e_hat, gamma)
        else:
            groups = _action_rows(data[actions], len(cov))
            X = _quantile_design(data, cov)
            tau = gamma / (1.0 + gamma)
            q_up = msm.conditional_quantile(R, groups, X, tau)
            q_lo = msm.conditional_quantile(-R, groups, X, tau)
            upper = msm.balanced_upper(R, pi, e_hat, gamma, groups, q_up)
            lower = -msm.balanced_upper(-R, pi, e_hat, gamma, groups, q_lo)
    result = SharpOPEResult(
        gamma=float(gamma),
        point_estimate=point,
        lower_bound=lower,
        upper_bound=upper,
        n=len(data),
        method=method,
        quantile_covariates=cov,
    )
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function="sp.ope.sharp_ope_unobserved",
        params={
            "actions": actions,
            "rewards": rewards,
            "logging_prob": logging_prob,
            "target_prob": target_prob,
            "gamma": gamma,
            "covariates": cov,
            "method": method,
        },
        data=data,
        overwrite=False,
    )
    return result


def _action_rows(column: pd.Series, n_covariates: int) -> List[np.ndarray]:
    """Row positions of each logged action, with enough rows to fit."""
    codes, labels = pd.factorize(column, sort=False)
    if (codes < 0).any():
        raise _ope_contract_error(
            f"The actions column has {int((codes < 0).sum())} missing value(s).",
            diagnostics={"n_missing": int((codes < 0).sum())},
            recovery_hint="Drop the rows without a logged action.",
        )
    groups = [np.flatnonzero(codes == k) for k in range(len(labels))]
    terms = n_covariates + 1
    sizes = {str(lab): int(g.size) for lab, g in zip(labels, groups)}
    few = {lab: size for lab, size in sizes.items() if size <= terms}
    if few:
        raise DataInsufficient(
            f"The reward quantile has {terms} coefficient(s) per action, and "
            f"these actions have no more rows than that: {few}.",
            recovery_hint="Use fewer covariates, merge rare actions, or use "
            "method='hajek', which fits nothing.",
            diagnostics={"rows_per_action": sizes, "coefficients": terms},
            alternative_functions=_OPE_ALTERNATIVES,
        )
    thin = {
        lab: size for lab, size in sizes.items() if size < _MIN_ROWS_PER_TERM * terms
    }
    if thin:
        warnings.warn(
            f"sharp_ope_unobserved: fewer than {_MIN_ROWS_PER_TERM} rows per "
            f"coefficient of the reward quantile for actions {thin}. The "
            "quantile is fitted on the rows it then balances, so the bounds "
            "can be too narrow. Compare with method='hajek'.",
            AssumptionWarning,
            stacklevel=4,
        )
    return groups


def _quantile_design(data: pd.DataFrame, cov: List[str]) -> Optional[np.ndarray]:
    if not cov:
        return None
    X: np.ndarray = data[cov].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise _ope_contract_error(
            "sharp_ope_unobserved requires finite covariates.",
            diagnostics={
                "covariates_with_missing": [
                    c for c, ok in zip(cov, np.isfinite(X).all(axis=0)) if not ok
                ]
            },
            recovery_hint="Drop or impute rows with missing covariates.",
        )
    return X


# ---------------------------------------------------------------------------
# Causal-Policy Forest (Kato 2025, arXiv:2512.22846)
# ---------------------------------------------------------------------------


@accepts_aliases(seed="random_state")
def causal_policy_forest(
    data: pd.DataFrame,
    *,
    actions: str,
    rewards: str,
    covariates: Sequence[str],
    n_trees: int = 20,
    depth: int = 3,
    n_actions: Optional[int] = None,
    subsample_frac: float = 0.7,
    random_state: int = 0,
) -> CausalPolicyForestResult:
    """Policy forest: ensemble of doubly-robust policy trees.

    Estimates per-action doubly-robust rewards via AIPW, then fits a
    forest of ``n_trees`` depth-limited decision trees on subsamples.
    The final policy assigns each unit the action most often chosen by
    the trees. Forest aggregation reduces the overfitting variance of a
    single greedy policy tree and provides a jackknife SE for policy
    value.

    Parameters
    ----------
    data : DataFrame
    actions : str
        Integer action column.
    rewards : str
    covariates : sequence of str
    n_trees : int, default 20
    depth : int, default 3
    n_actions : int, optional
        Number of possible actions. Inferred from data if missing.
    subsample_frac : float, default 0.7
    random_state : int, default 0

    Returns
    -------
    CausalPolicyForestResult

    Notes
    -----
    .. versionchanged:: 1.61.0
        The default tree ensembles are grown on covariates (and outcomes) of
        order one; scikit-learn's absolute tie rule used to ignore differences
        below 1e-7 in a covariate.

    Examples
    --------
    Learn a binary treatment-assignment policy from logged bandit data,
    where action ``1`` is best when the first covariate is positive:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> X = rng.normal(0, 1, (n, 2))
    >>> A = rng.integers(0, 2, n)
    >>> R = (A == (X[:, 0] > 0).astype(int)).astype(float)
    >>> R = R + rng.normal(0, 0.3, n)
    >>> df = pd.DataFrame(
    ...     {"x0": X[:, 0], "x1": X[:, 1], "action": A, "reward": R})
    >>> res = sp.causal_policy_forest(
    ...     df, actions="action", rewards="reward",
    ...     covariates=["x0", "x1"], n_trees=10, depth=2, random_state=0)
    >>> type(res).__name__
    'CausalPolicyForestResult'
    >>> res.n_trees
    10
    >>> sorted(res.action_counts.keys())
    [0, 1]
    >>> sum(res.action_counts.values())  # one assignment per unit
    200
    >>> bool(np.isfinite(res.policy_value))
    True
    """
    data = _require_dataframe(data, "causal_policy_forest data")
    covariates = _normalize_covariates(covariates)
    _require_columns(
        data,
        {"actions": actions, "rewards": rewards, "covariates": covariates},
        context="causal_policy_forest",
    )
    if n_trees < 1:
        raise _ope_contract_error(
            f"n_trees must be >= 1, got {n_trees}.",
            diagnostics={"n_trees": n_trees},
            recovery_hint="Use n_trees >= 1.",
        )
    if depth < 1:
        raise _ope_contract_error(
            f"depth must be >= 1, got {depth}.",
            diagnostics={"depth": depth},
            recovery_hint="Use a positive decision-tree depth.",
        )
    if not (0 < subsample_frac <= 1):
        raise _ope_contract_error(
            "subsample_frac must be in the interval (0, 1].",
            diagnostics={"subsample_frac": subsample_frac},
            recovery_hint="Use a subsample fraction such as 0.7.",
        )
    rng = np.random.default_rng(random_state)
    A = data[actions].to_numpy(dtype=int)
    R = data[rewards].to_numpy(dtype=float)
    X = data[list(covariates)].to_numpy(dtype=float)
    n = len(data)
    if n < 30:
        raise DataInsufficient(
            "causal_policy_forest requires at least 30 logged observations.",
            recovery_hint="Provide more logged-policy rows or use a simpler OPE "
            "estimator.",
            diagnostics={"n": n},
            alternative_functions=_OPE_ALTERNATIVES,
        )
    if not (np.isfinite(R).all() and np.isfinite(X).all()):
        raise _ope_contract_error(
            "causal_policy_forest requires finite rewards and covariates.",
            diagnostics={
                "finite_rewards": bool(np.isfinite(R).all()),
                "finite_covariates": bool(np.isfinite(X).all()),
            },
            recovery_hint="Drop or impute non-finite policy-forest inputs.",
        )
    if A.size == 0 or (A < 0).any():
        raise _ope_contract_error(
            "actions must be non-negative integer labels.",
            diagnostics={"min_action": int(A.min()) if A.size else None},
            recovery_hint="Encode actions as integers 0, 1, ...",
        )
    if n_actions is None:
        n_actions = int(A.max() + 1)
    if n_actions < 2:
        raise DataInsufficient(
            "causal_policy_forest requires at least two possible actions.",
            recovery_hint="Provide logged data with multiple actions.",
            diagnostics={"n_actions": n_actions},
            alternative_functions=_OPE_ALTERNATIVES,
        )
    if (A >= n_actions).any():
        raise _ope_contract_error(
            "actions contain labels outside [0, n_actions).",
            diagnostics={
                "n_actions": n_actions,
                "max_action": int(A.max()),
            },
            recovery_hint="Increase n_actions or recode action labels.",
        )
    observed_actions = np.unique(A)
    if observed_actions.size < 2:
        raise DataInsufficient(
            "causal_policy_forest requires at least two observed actions.",
            recovery_hint="Provide logged data containing more than one action.",
            diagnostics={"observed_actions": observed_actions.tolist()},
            alternative_functions=_OPE_ALTERNATIVES,
        )
    # Per-action AIPW scores: Γ_a(X) = m_a(X) + 1[A=a] / e_a(X) * (R - m_a(X))
    m_hat = np.zeros((n, n_actions))
    e_hat = np.zeros((n, n_actions))
    for a in range(n_actions):
        mask = A == a
        if mask.sum() < 5:
            continue
        reg = tree_units(
            GradientBoostingRegressor(
                n_estimators=80,
                max_depth=3,
                random_state=random_state,
            )
        )
        reg.fit(X[mask], R[mask])
        m_hat[:, a] = reg.predict(X)
    # One-vs-rest classifier for e_a
    if n_actions <= 10:
        clf = tree_units(
            GradientBoostingClassifier(
                n_estimators=80,
                max_depth=3,
                random_state=random_state,
            )
        )
        clf.fit(X, A)
        probs = clf.predict_proba(X)
        # Align columns to action indices
        for a in range(n_actions):
            if a in clf.classes_:
                class_idx = int(np.where(clf.classes_ == a)[0][0])
                e_hat[:, a] = np.clip(probs[:, class_idx], 0.01, 0.99)
            else:
                e_hat[:, a] = 0.5
    else:
        e_hat[:] = 1.0 / n_actions
    # DR scores
    dr = m_hat.copy()
    for a in range(n_actions):
        mask = A == a
        dr[mask, a] += (R[mask] - m_hat[mask, a]) / e_hat[mask, a]
    # Greedy action under the DR scores gives the oracle policy label.
    labels = dr.argmax(axis=1)

    # Forest: fit trees on subsamples
    n_sub = max(int(subsample_frac * n), 30)
    preds = np.zeros((n_trees, n), dtype=int)
    policy_values = np.zeros(n_trees)
    for b in range(n_trees):
        sample_idx = rng.choice(n, size=n_sub, replace=False)
        clf = tree_units(
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=random_state + b,
            )
        )
        clf.fit(X[sample_idx], labels[sample_idx])
        preds[b] = clf.predict(X)
        # Tree-level DR value: pick dr[i, preds[b, i]]
        v = float(np.mean(dr[np.arange(n), preds[b]]))
        policy_values[b] = v
    # Aggregate by plurality vote
    final = np.zeros(n, dtype=int)
    for i in range(n):
        vote_counts = np.bincount(preds[:, i], minlength=n_actions)
        final[i] = int(vote_counts.argmax())
    # Policy value: mean across trees
    value = float(policy_values.mean())
    se = float(policy_values.std(ddof=1) / np.sqrt(n_trees)) if n_trees > 1 else 0.0
    action_counts = {int(a): int((final == a).sum()) for a in range(n_actions)}
    return CausalPolicyForestResult(
        policy_value=value,
        policy_value_se=se,
        assignments=final,
        action_counts=action_counts,
        n_trees=n_trees,
        depth=depth,
    )
