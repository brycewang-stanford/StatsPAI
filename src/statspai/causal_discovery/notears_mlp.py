"""Nonlinear NOTEARS: a DAG of small neural networks ([@zheng2020learning]).

Every variable is a one-hidden-layer network of all the others,

    x_j = w_j' sigmoid(A_j x + a_j) + b_j + noise.

Variable ``i`` does not enter the equation of ``j`` exactly when column
``i`` of the first-layer weights ``A_j`` is zero, so the matrix
``W[i, j] = || A_j[:, i] ||`` plays the role of the weights of the linear
model and the same smooth constraint ``tr(exp(W o W)) = d`` keeps it
acyclic. The augmented Lagrangian schedule is that of ``sp.notears``.

Written in NumPy with the gradient by hand and solved by L-BFGS-B, with the
parametrisation of the authors' PyTorch code (Apache-2.0), so the two take
the same path from the same starting values.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import expit

from .._input_validation import check_columns, require_finite
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._data import check_gaussian_columns, numeric_columns, warn_if_cyclic

__all__ = ["notears_mlp"]


class _MLPProblem:
    """Objective, gradient and bounds over one flat parameter vector.

    Layout: first layer ``P`` (d*m, d) and its bias (d*m), then ``N`` and
    its bias, then the second layer (d, m) and its bias (d). The first-layer
    weights are ``P - N`` with both parts non-negative, which makes the L1
    penalty smooth; the bias is split the same way only to keep the steps of
    the optimiser those of the reference code.
    """

    def __init__(self, X: np.ndarray, m: int, lambda1: float, lambda2: float):
        self.X = X
        self.n, self.d = X.shape
        self.m = m
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        d = self.d
        sizes = [d * m * d, d * m, d * m * d, d * m, d * m, d]
        self.cuts = np.concatenate([[0], np.cumsum(sizes)])
        self.size = int(self.cuts[-1])
        free: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]
        # row (j, unit), column i: no variable enters its own equation
        weights: List[Tuple[Optional[float], Optional[float]]] = [
            (0.0, 0.0) if i == j else (0.0, None)
            for j in range(d)
            for _ in range(m)
            for i in range(d)
        ]
        self.bounds = (weights + free * (d * m)) * 2 + free * (d * m + d)

    def start(self, seed: int) -> np.ndarray:
        """Uniform starting values with the spread of the reference code."""
        rng = np.random.default_rng(seed)
        theta = np.empty(self.size)
        first = self.cuts[4]
        theta[:first] = rng.uniform(-1, 1, first) / np.sqrt(self.d)
        theta[first:] = rng.uniform(-1, 1, self.size - first) / np.sqrt(self.m)
        return theta

    def unpack(self, theta: np.ndarray) -> List[np.ndarray]:
        c, d, m = self.cuts, self.d, self.m
        parts = [theta[c[k] : c[k + 1]] for k in range(6)]
        return [
            parts[0].reshape(d * m, d),
            parts[1],
            parts[2].reshape(d * m, d),
            parts[3],
            parts[4].reshape(d, m),
            parts[5],
        ]

    def squared_weights(self, theta: np.ndarray) -> np.ndarray:
        """``W o W``: entry (i, j) is the squared norm of column i of A_j."""
        P, _, N, _, _, _ = self.unpack(theta)
        F = (P - N).reshape(self.d, self.m, self.d)
        return np.asarray(np.sum(F * F, axis=1).T)

    def h(self, theta: np.ndarray) -> float:
        return float(np.trace(expm(self.squared_weights(theta))) - self.d)

    def fitted(self, theta: np.ndarray) -> np.ndarray:
        P, bp, N, bn, V, c = self.unpack(theta)
        H = expit(self.X @ (P - N).T + (bp - bn)).reshape(self.n, self.d, self.m)
        return np.asarray(np.einsum("njm,jm->nj", H, V) + c)

    def objective(
        self, theta: np.ndarray, rho: float, alpha: float
    ) -> Tuple[float, np.ndarray]:
        """Augmented Lagrangian and its gradient."""
        n, d, m = self.n, self.d, self.m
        P, bp, N, bn, V, c = self.unpack(theta)
        F = P - N
        H = expit(self.X @ F.T + (bp - bn)).reshape(n, d, m)
        R = np.einsum("njm,jm->nj", H, V) + c - self.X
        A = np.sum(F.reshape(d, m, d) ** 2, axis=1).T
        E = expm(A)
        h = float(np.trace(E) - d)
        value = (
            0.5 / n * float(np.sum(R * R))
            + 0.5 * rho * h * h
            + alpha * h
            + 0.5 * self.lambda2 * float(np.sum(F * F) + np.sum(V * V))
            + self.lambda1 * float(P.sum() + N.sum())
        )
        back = (R[:, :, None] * V[None, :, :] * H * (1.0 - H)).reshape(n, d * m) / n
        g_bias = back.sum(axis=0)
        # d h / d F[(j, u), i] = 2 F[(j, u), i] * exp(A)'[i, j]
        slope = np.repeat(E, m, axis=0)
        g_F = back.T @ self.X + (self.lambda2 + 2.0 * (rho * h + alpha) * slope) * F
        g_V = np.einsum("nj,njm->jm", R, H) / n + self.lambda2 * V
        gradient = np.concatenate(
            [
                (g_F + self.lambda1).ravel(),
                g_bias,
                (-g_F + self.lambda1).ravel(),
                -g_bias,
                g_V.ravel(),
                R.mean(axis=0),
            ]
        )
        return value, gradient

    def solve(
        self, theta: np.ndarray, max_iter: int, h_tol: float, rho_max: float
    ) -> Tuple[np.ndarray, float]:
        """Algorithm 1 of Zheng et al. (2018), as in ``sp.notears``."""
        rho, alpha, h = 1.0, 0.0, np.inf
        for _ in range(max_iter):
            while rho < rho_max:
                theta = np.asarray(
                    minimize(
                        self.objective,
                        theta,
                        args=(rho, alpha),
                        jac=True,
                        method="L-BFGS-B",
                        bounds=self.bounds,
                    ).x
                )
                h_new = self.h(theta)
                if h_new <= 0.25 * h:
                    break
                rho *= 10.0
            h = h_new
            alpha += rho * h
            if h <= h_tol or rho >= rho_max:
                break
        return theta, h


def notears_mlp(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    *,
    hidden: int = 10,
    lambda1: float = 0.01,
    lambda2: float = 0.01,
    w_threshold: float = 0.3,
    standardize: bool = True,
    max_iter: int = 100,
    h_tol: float = 1e-8,
    rho_max: float = 1e16,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Learn a nonlinear DAG by NOTEARS with neural networks (NOTEARS-MLP).

    The nonlinear counterpart of :func:`sp.notears`: each variable is a
    one-hidden-layer network of the others and the graph is read from the
    first-layer weights.

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with a missing value are dropped.
    variables : list of str, optional
        Columns to use. All numeric columns by default.
    hidden : int, default 10
        Units of the hidden layer.
    lambda1 : float, default 0.01
        L1 penalty on the first-layer weights. Higher is sparser.
    lambda2 : float, default 0.01
        L2 penalty on all weights.
    w_threshold : float, default 0.3
        Edges with a first-layer norm below it are dropped.
    standardize : bool, default True
        Scale the columns to unit variance first, as :func:`sp.notears`
        does. ``False`` fits the raw columns, as the authors' code does.
    max_iter : int, default 100
        Maximum number of dual steps.
    h_tol : float, default 1e-8
        Tolerance of the acyclicity constraint.
    rho_max : float, default 1e16
        Largest penalty parameter.
    seed : int, default 42
        Seed of the starting values. The problem is not convex, so another
        seed can end at another graph.

    Returns
    -------
    dict
        The keys of :func:`sp.notears`: ``'adjacency'`` (first-layer norms,
        ``[i, j]`` for ``i -> j``, never negative), ``'edges'``, ``'dag'``,
        ``'variables'``, ``'h_value'``, ``'is_dag'``, ``'n_edges'``,
        ``'n_obs'``, and ``'weights'`` (the norms before thresholding),
        ``'mse'`` (mean squared error by variable) and the penalties.

    Notes
    -----
    Like the linear version this is a least-squares score, so the edges'
    directions lean on the variables' scales: on raw data a variable with a
    larger variance tends to come out later in the order. Standardising
    removes that help, and directions are then less often right than the
    skeleton. ``sp.resit`` uses the independence of the noise instead.

    At the default penalties the empty graph is a local optimum for a
    dependence with no linear part, such as ``y = x**2`` with ``x``
    symmetric around 0, and the usual starting values end there; the
    authors' code does the same. ``lambda1=lambda2=0.001`` finds such an
    edge, and ``sp.kci_test`` tests for one.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> a = rng.normal(size=200)
    >>> b = 2 * np.sin(a) + 0.3 * rng.normal(size=200)
    >>> df = pd.DataFrame({"a": a, "b": b, "c": rng.normal(size=200)})
    >>> res = sp.notears_mlp(df)
    >>> [tuple(sorted(e[:2])) for e in res["edges"]]
    [('a', 'b')]
    >>> res["is_dag"]
    True

    References
    ----------
    [@zheng2020learning], [@zheng2018dags]
    """
    names = list(variables) if variables is not None else numeric_columns(data)
    check_columns(data, {"variables": names}, function="sp.notears_mlp")
    if len(names) < 2:
        raise MethodIncompatibility(
            f"notears_mlp: needs at least two numeric columns, got {names}.",
            recovery_hint="Pass variables=[...] with two or more columns.",
        )
    text = [c for c in names if not pd.api.types.is_numeric_dtype(data[c])]
    if text:
        raise MethodIncompatibility(
            f"notears_mlp: needs numeric columns; {text} are not.",
            recovery_hint="For categorical data use sp.pc_algorithm("
            "ci_test='chi-square').",
            diagnostics={"non_numeric_columns": text},
        )
    if int(hidden) < 1 or min(lambda1, lambda2, w_threshold) < 0:
        raise MethodIncompatibility(
            "notears_mlp: hidden must be at least 1 and the penalties and the "
            "threshold non-negative.",
            recovery_hint="Use hidden=10, lambda1=0.01, lambda2=0.01.",
            diagnostics={"hidden": hidden, "lambda1": lambda1, "lambda2": lambda2},
        )
    require_finite(data, names, function="sp.notears_mlp")
    X = data[names].dropna().to_numpy(dtype=float)
    if len(X) < 20:
        raise DataInsufficient(
            f"notears_mlp: {len(X)} complete rows; at least 20 needed.",
            recovery_hint="Use more rows.",
        )
    check_gaussian_columns(X, names, "notears_mlp")
    if standardize:
        X = (X - X.mean(axis=0)) / X.std(axis=0)
    problem = _MLPProblem(X, int(hidden), float(lambda1), float(lambda2))
    theta, h_value = problem.solve(
        problem.start(int(seed)), int(max_iter), float(h_tol), float(rho_max)
    )
    norms = np.sqrt(problem.squared_weights(theta))
    W = np.where(norms < w_threshold, 0.0, norms)
    is_dag = warn_if_cyclic(W, "notears_mlp", h_value)
    edges = [
        (names[i], names[j], float(W[i, j]))
        for i, j in zip(*np.nonzero(W))  # noqa: B905
    ]
    edges.sort(key=lambda e: e[2], reverse=True)
    from ._viz import DAGDict

    residual = X - problem.fitted(theta)
    return DAGDict(
        {
            "adjacency": pd.DataFrame(W, index=names, columns=names),
            "weights": pd.DataFrame(norms, index=names, columns=names),
            "edges": edges,
            "dag": pd.DataFrame((W > 0).astype(int), index=names, columns=names),
            "variables": names,
            "h_value": h_value,
            "is_dag": is_dag,
            "n_edges": len(edges),
            "n_obs": len(X),
            "mse": pd.Series((residual**2).mean(axis=0), index=names),
            "hidden": int(hidden),
            "lambda1": float(lambda1),
            "lambda2": float(lambda2),
            "w_threshold": float(w_threshold),
            "standardize": bool(standardize),
        }
    )
