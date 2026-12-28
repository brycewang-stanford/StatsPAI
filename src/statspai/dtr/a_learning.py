"""
A-learning for dynamic treatment regimes (Murphy 2003; Schulte et al.
2014).

Unlike Q-learning, A-learning models **only** the contrast function
:math:`C_k(H_k) = E[Y(1) - Y(0) \\mid H_k]` at each stage, sidestepping
the need to specify the (often nuisance) main-effect model of the Q-
function. The cost is additional moment conditions requiring a
propensity model :math:`\\pi_k(H_k) = P(A_k = 1 \\mid H_k)`.

The two-stage estimator follows Robins (2004) G-estimation with
propensity-weighted residuals.

At each stage k (backward):

.. math::

    C_k(H_k; \\psi) = H_k^\\top \\psi_k

and we solve

.. math::

    \\sum_i (A_{k,i} - \\pi_{k,i})\\, H_{k,i}\\,
    (\\tilde Y_i - C_k(H_{k,i}; \\psi_k) A_{k,i}) = 0.

After getting :math:`\\hat\\psi_k`, we update
:math:`\\tilde Y_i \\leftarrow \\tilde Y_i - A_{k,i} \\cdot C_k(H_{k,i}; \\hat\\psi_k)`
plus the max-advantage term.

References
----------
Murphy, S. A. (2003). "Optimal dynamic treatment regimes." *JRSS B*,
65(2), 331-355. [@murphy2003optimal]

Schulte, P. J., Tsiatis, A. A., Laber, E. B., & Davidian, M. (2014).
"Q- and A-learning methods for estimating optimal dynamic treatment
regimes." *Statistical Science*, 29(4), 640-661. [@schulte2014mathbf]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import require_complete
from .._result_serialize import ResultProtocolMixin
from ._stacked import solve_blip
from .g_estimation import _full_rank, _logit_fit_predict


@dataclass
class ALearningResult(ResultProtocolMixin):
    """Result of :func:`statspai.a_learning`.

    Fields: ``psi``, ``value``, ``optimal_actions``, ``K``, ``n_obs``,
    ``detail``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x1 = rng.normal(size=n); a1 = rng.integers(0, 2, n)
    >>> x2 = x1 + rng.normal(size=n); a2 = rng.integers(0, 2, n)
    >>> y = x1 + a1 * (1 + x1) + a2 * (0.5 - x2) + rng.normal(size=n)
    >>> df = pd.DataFrame({"x1": x1, "a1": a1, "x2": x2, "a2": a2, "y": y})
    >>> res = sp.a_learning(df, y="y", actions=["a1", "a2"],
    ...     stage_covariates=[["x1"], ["x2"]])
    >>> isinstance(res, sp.ALearningResult)
    True
    """

    psi: List[np.ndarray]
    value: float
    optimal_actions: np.ndarray
    K: int
    n_obs: int
    detail: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:  # pragma: no cover
        lines = [
            "A-learning DTR",
            "---------------",
            f"  stages    : {self.K}",
            f"  N         : {self.n_obs}",
            f"  value V   : {self.value:.4f}",
            "",
        ]
        for k, psi_k in enumerate(self.psi):
            lines.append(
                f"  stage {k + 1} psi (contrast coef): {np.round(psi_k, 4).tolist()}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return f"ALearningResult(K={self.K}, V={self.value:.4f})"


@accepts_aliases(_strict=True, outcome="y")
def a_learning(
    data: pd.DataFrame,
    y: str,
    actions: Sequence[str],
    stage_covariates: Sequence[Sequence[str]],
    baseline: Optional[Sequence[str]] = None,
    propensity_bounds: tuple = (0.05, 0.95),
) -> ALearningResult:
    """
    G-estimation / A-learning for a K-stage binary-action DTR.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Final outcome column (``outcome=`` is accepted as an alias).
    actions : sequence of str, length K
    stage_covariates : sequence of sequences of str
        Covariates observed just before stage k's decision.
    baseline : sequence of str, optional
    propensity_bounds : (float, float), default (0.05, 0.95)
        Limits of the fitted propensities. ``(0, 1)`` leaves them as
        fitted; tighter limits leave out most of what rows with a nearly
        certain action say about the blip. Where they bind, the equation
        relies on the outcome without treatment not varying with the history.

    Returns
    -------
    ALearningResult

    Notes
    -----
    The propensity of each stage is an unpenalised logistic regression on
    the stage's history, and the blip parameters solve
    ``sum (A - pi) H (Y - b - A H'psi) = 0`` with an intercept ``b`` for the
    treatment-free outcome. With propensities inside ``propensity_bounds``
    this is R ``DTRreg::DTRreg(method="gest", weight="none")`` with an
    intercept-only treatment-free model. The outcome
    carried back to an earlier stage adds each later stage's regret evaluated
    at the observed history. With three or more stages DTRreg instead decides
    a later recommendation with the intermediate actions replaced by their
    recommended values, so its earliest-stage estimates can differ.

    .. versionchanged:: 1.67.0
        The equation had no intercept. That is harmless with the fitted
        propensities, but where ``propensity_bounds`` cut some off the blip
        depended on the origin of the outcome and could be far off when its
        mean is large against its spread.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x1 = rng.normal(size=n); a1 = rng.integers(0, 2, n)
    >>> x2 = x1 + rng.normal(size=n); a2 = rng.integers(0, 2, n)
    >>> y = x1 + a1 * (1 + x1) + a2 * (0.5 - x2) + rng.normal(size=n)
    >>> df = pd.DataFrame({"x1": x1, "a1": a1, "x2": x2, "a2": a2, "y": y})
    >>> res = sp.a_learning(df, y="y", actions=["a1", "a2"],
    ...     stage_covariates=[["x1"], ["x2"]])
    >>> res.K
    2
    """
    actions = list(actions)
    stage_covs: List[List[str]] = [list(c) for c in stage_covariates]
    if len(actions) != len(stage_covs):
        raise ValueError("actions and stage_covariates must have equal length")
    K = len(actions)
    df = data.copy().reset_index(drop=True)
    n = len(df)
    baseline = list(baseline or [])
    require_complete(
        data,
        [y, *actions, *baseline, *(c for cs in stage_covs for c in cs)],
        function="a_learning",
        why="every stage is fitted on the same people",
    )

    def build_hist(k: int) -> np.ndarray:
        hist = list(baseline)
        for j in range(k):
            hist += [actions[j]] + stage_covs[j]
        hist += stage_covs[k]
        if not hist:
            return np.ones((n, 1))
        X = df[hist].to_numpy(dtype=float)
        return np.column_stack([np.ones(n), X])

    Y_tilde = df[y].to_numpy(dtype=float).copy()
    psis: List[np.ndarray] = []
    optimal_actions = np.zeros((n, K), dtype=int)

    for k in reversed(range(K)):
        H = build_hist(k)
        A = df[actions[k]].to_numpy(dtype=int).astype(float)

        # Propensity model
        if len(np.unique(A)) == 1:
            pi = np.full(n, np.mean(A))
        else:
            # unpenalised maximum likelihood, solved to 1e-12: the estimating
            # equation below is exact only at the propensity score's own
            # score equation (a loosely converged fit moved psi by ~1e-4)
            pi = _logit_fit_predict(_full_rank(H), A)
        pi = np.clip(pi, *propensity_bounds)

        # G-estimation moment: sum (A - pi) H (Y - b - A H'psi) = 0
        psi_k = solve_blip(H, A, pi, Y_tilde)
        psis.append(psi_k)

        contrast = H @ psi_k
        optimal_actions[:, k] = (contrast > 0).astype(int)
        # Update pseudo-outcome:
        # Y_tilde <- Y_tilde - (A - d*(H)) * C(H; psi)
        best = optimal_actions[:, k].astype(float)
        Y_tilde = Y_tilde - (A - best) * contrast

    psis = list(reversed(psis))
    value = float(np.mean(Y_tilde))
    return ALearningResult(
        psi=psis,
        value=value,
        optimal_actions=optimal_actions,
        K=K,
        n_obs=n,
    )


__all__ = ["a_learning", "ALearningResult"]
