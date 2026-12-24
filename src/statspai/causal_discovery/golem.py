"""GOLEM: linear DAG learning by a penalised likelihood ([@ng2020role]).

NOTEARS minimises least squares under a hard acyclicity constraint. GOLEM
minimises the Gaussian likelihood of ``x = B' x + e``, whose
``log |det(I - B)|`` term already favours acyclic graphs, with soft
penalties in place of the constraint: one unconstrained problem instead of
a sequence of them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

from .._input_validation import check_columns, require_finite
from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility
from ._data import check_gaussian_columns, is_acyclic_matrix, numeric_columns

__all__ = ["golem"]


def _score(
    B: np.ndarray, S: np.ndarray, equal: bool, lambda2: float
) -> Tuple[float, np.ndarray]:
    """Smooth part of the GOLEM objective and its gradient.

    ``S = X'X``. Minus the profile log-likelihood (up to constants) over
    one common or ``d`` separate noise variances, plus ``lambda2 * h(B)``.
    """
    d = B.shape[0]
    M = np.eye(d) - B
    SM = S @ M
    rss = np.einsum("ij,ij->j", M, SM)
    sign, logdet = np.linalg.slogdet(M)
    # exp(700) is near the largest double; a step that far is rejected
    if sign == 0 or rss.min() <= 0 or np.abs(B * B).sum(axis=0).max() > 700:
        return np.inf, np.zeros_like(B)
    E = expm(B * B)
    value = lambda2 * float(np.trace(E) - d) - float(logdet)
    if equal:
        value += 0.5 * d * float(np.log(rss.sum()))
        grad = -d * SM / rss.sum()
    else:
        value += 0.5 * float(np.log(rss).sum())
        grad = -SM / rss
    grad = grad + np.linalg.inv(M).T + 2.0 * lambda2 * E.T * B
    return value, grad


def _minimise(
    S: np.ndarray,
    equal: bool,
    lambda1: float,
    lambda2: float,
    start: np.ndarray,
    max_iter: int,
) -> Tuple[np.ndarray, float, bool]:
    """L-BFGS-B over ``B = B+ - B-``, both parts non-negative, zero diagonal."""
    d = S.shape[0]
    off = ~np.eye(d, dtype=bool).ravel()
    bounds = [(0.0, None) if o else (0.0, 0.0) for o in off] * 2

    def objective(b: np.ndarray) -> Tuple[float, np.ndarray]:
        B = (b[: d * d] - b[d * d :]).reshape(d, d)
        value, grad = _score(B, S, equal, lambda2)
        g = grad.ravel()
        return value + lambda1 * float(b.sum()), np.concatenate(
            [g + lambda1, -g + lambda1]
        )

    b0 = start.ravel()
    fit = minimize(
        objective,
        np.concatenate([np.maximum(b0, 0), np.maximum(-b0, 0)]),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": max_iter,
            "ftol": 0.0,
            "gtol": 1e-10,
            "maxfun": 10**6,
            "maxcor": 30,
        },
    )
    B = (fit.x[: d * d] - fit.x[d * d :]).reshape(d, d)
    return B, float(fit.fun), bool(fit.status != 1)


def _prune_to_dag(W: np.ndarray) -> Tuple[np.ndarray, int]:
    """Drop the weakest edges until no directed cycle is left."""
    W = W.copy()
    dropped = 0
    while not is_acyclic_matrix(W):
        size = np.where(W != 0, np.abs(W), np.inf)
        W[np.unravel_index(int(np.argmin(size)), W.shape)] = 0.0
        dropped += 1
    return W, dropped


def golem(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    *,
    noise: Literal["equal", "unequal"] = "equal",
    lambda1: Optional[float] = None,
    lambda2: float = 5.0,
    w_threshold: float = 0.3,
    standardize: bool = False,
    max_iter: int = 10000,
) -> Dict[str, Any]:
    """
    Learn a linear DAG by the penalised likelihood of GOLEM.

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with a missing value are dropped.
        The columns are centred.
    variables : list of str, optional
        Columns to use. All numeric columns by default.
    noise : {'equal', 'unequal'}, default 'equal'
        Noise variances of the equations. ``'equal'`` (GOLEM-EV) assumes
        one common variance, which is also what makes the directions of a
        linear Gaussian graph identifiable. ``'unequal'`` (GOLEM-NV) lets
        them differ and starts from the ``'equal'`` solution; the graph is
        then determined up to Markov equivalence only.
    lambda1 : float, optional
        L1 penalty; the authors' 0.02 under ``'equal'`` and 0.002 under
        ``'unequal'`` by default.
    lambda2 : float, default 5.0
        Weight of the acyclicity penalty ``tr(exp(B o B)) - d``.
    w_threshold : float, default 0.3
        Coefficients at most this large in absolute value are dropped.
        Should a cycle remain, its weakest edges go next.
    standardize : bool, default False
        Scale the columns to unit variance first. That breaks the equal
        variance assumption, so it belongs with ``noise='unequal'``.
    max_iter : int, default 10000
        Iterations of the optimiser.

    Returns
    -------
    dict
        The keys of :func:`sp.notears`: ``'adjacency'`` (``[i, j]`` is the
        coefficient of ``i`` in the equation of ``j``), ``'edges'``,
        ``'dag'``, ``'variables'``, ``'h_value'`` (before thresholding),
        ``'is_dag'``, ``'n_edges'``, ``'n_obs'``; and ``'weights'`` (before
        thresholding), ``'score'`` (the penalised objective),
        ``'n_pruned'`` (edges removed to break cycles), ``'noise'`` and the
        penalties.

    Notes
    -----
    The authors run a fixed number of Adam steps from zero. The same
    objective is minimised here by L-BFGS-B to a tight tolerance, from the
    same starting point, which takes a fraction of a second and ends at an
    objective at least as low.

    Under ``'unequal'`` the starting point is part of the method: the
    objective has lower values at graphs that are wrong, and the solution
    next to the ``'equal'`` one is the good one. In 20 draws of five
    variables and 2,000 rows it had the right equivalence class every
    time, against 5 for the lower of that and a start at zero. It can
    still miss when the noise variances differ a lot.

    The equal-variance score reads directions off the scales of the
    variables. Do not use it on columns whose units are arbitrary.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> a, e1, e2 = rng.normal(size=(3, 1000))
    >>> b = 1.2 * a + e1
    >>> df = pd.DataFrame({"c": -0.9 * b + e2, "b": b, "a": a})
    >>> res = sp.golem(df)
    >>> [(i, j, round(w, 1)) for i, j, w in res["edges"]]
    [('a', 'b', 1.2), ('b', 'c', -0.9)]

    References
    ----------
    [@ng2020role]
    """
    if noise not in ("equal", "unequal"):
        raise MethodIncompatibility(
            f"golem: noise={noise!r} is not 'equal' or 'unequal'.",
            recovery_hint="Use noise='equal' for GOLEM-EV, 'unequal' for GOLEM-NV.",
        )
    names = list(variables) if variables is not None else numeric_columns(data)
    check_columns(data, {"variables": names}, function="sp.golem")
    if len(names) < 2:
        raise MethodIncompatibility(
            f"golem: needs at least two numeric columns, got {names}.",
            recovery_hint="Pass variables=[...] with two or more columns.",
        )
    text = [c for c in names if not pd.api.types.is_numeric_dtype(data[c])]
    if text:
        raise MethodIncompatibility(
            f"golem: needs numeric columns; {text} are not.",
            recovery_hint="For categorical data use sp.pc_algorithm("
            "ci_test='chi-square').",
            diagnostics={"non_numeric_columns": text},
        )
    if min(lambda2, w_threshold, 0.0 if lambda1 is None else lambda1) < 0:
        raise MethodIncompatibility(
            "golem: the penalties and the threshold must be non-negative.",
            recovery_hint="Use lambda2=5 and leave lambda1 at its default.",
        )
    require_finite(data, names, function="sp.golem")
    X = data[names].dropna().to_numpy(dtype=float)
    n, d = X.shape
    if n <= d:
        raise DataInsufficient(
            f"golem: {n} complete rows for {d} columns.",
            recovery_hint="Use more rows or fewer columns.",
        )
    check_gaussian_columns(X, names, "golem")
    X = X - X.mean(axis=0)
    if standardize:
        X = X / X.std(axis=0)
    S = X.T @ X
    l1_equal = 0.02 if lambda1 is None else float(lambda1)
    l1 = l1_equal
    B, score, done = _minimise(S, True, l1_equal, lambda2, np.zeros((d, d)), max_iter)
    if noise == "unequal":
        l1 = 0.002 if lambda1 is None else float(lambda1)
        B, score, done = _minimise(S, False, l1, lambda2, B, max_iter)
    if not np.isfinite(score):
        raise ConvergenceFailure(
            "golem: the objective is not finite at the solution.",
            recovery_hint="Standardise the columns or raise lambda1.",
        )
    if not done:
        import warnings

        from ..exceptions import ConvergenceWarning

        warnings.warn(
            f"golem: the optimiser stopped at max_iter={max_iter} before "
            "converging; raise max_iter.",
            ConvergenceWarning,
            stacklevel=2,
        )
    W = np.where(np.abs(B) <= w_threshold, 0.0, B)
    W, n_pruned = _prune_to_dag(W)
    edges = [
        (names[i], names[j], float(W[i, j]))
        for i, j in zip(*np.nonzero(W))  # noqa: B905
    ]
    edges.sort(key=lambda e: abs(e[2]), reverse=True)
    from ._viz import DAGDict

    return DAGDict(
        {
            "adjacency": pd.DataFrame(W, index=names, columns=names),
            "weights": pd.DataFrame(B, index=names, columns=names),
            "edges": edges,
            "dag": pd.DataFrame((W != 0).astype(int), index=names, columns=names),
            "variables": names,
            "h_value": float(np.trace(expm(B * B)) - d),
            "is_dag": True,
            "n_edges": len(edges),
            "n_obs": n,
            "score": score,
            "n_pruned": n_pruned,
            "converged": done,
            "noise": noise,
            "lambda1": l1,
            "lambda2": float(lambda2),
            "w_threshold": float(w_threshold),
            "standardize": bool(standardize),
        }
    )
