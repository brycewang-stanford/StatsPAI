"""Causal mechanisms of one node, fitted from data.

Each mechanism writes its node as ``x = f(parents, u)`` with ``u``
independent of the parents, and knows how to fit itself, how to draw ``u``,
how to evaluate ``f`` and, where ``f`` is invertible in ``u``, how to read
``u`` off an observation. :mod:`statspai.dag.fit_scm` strings them together.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility

ROOT_KINDS = ("empirical", "gaussian")
NUMERIC_KINDS = ("linear", "spline", "boosting")
LABEL_KINDS = ("logit", "boosting-classifier")


def is_label(col: pd.Series) -> bool:
    """True for columns that are categories rather than numbers."""
    return bool(
        not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col)
    )


class Encoder:
    """Parents to a numeric matrix: numbers as they are, labels as dummies
    against the first level seen."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.columns = list(frame.columns)
        self.levels: Dict[str, List[Any]] = {
            c: sorted(pd.unique(frame[c]), key=str)
            for c in self.columns
            if is_label(frame[c])
        }
        self.names: List[str] = []
        for c in self.columns:
            if c in self.levels:
                self.names += [f"{c}[{v}]" for v in self.levels[c][1:]]
            else:
                self.names.append(c)

    def __call__(self, frame: pd.DataFrame) -> np.ndarray:
        parts = []
        for c in self.columns:
            v = frame[c].to_numpy()
            if c not in self.levels:
                parts.append(np.asarray(v, dtype=float)[:, None])
                continue
            levels = self.levels[c]
            new = sorted({x for x in pd.unique(v) if x not in levels}, key=str)
            if new:
                raise MethodIncompatibility(
                    f"fit_scm: {c!r} takes value(s) {new} that the data the "
                    f"model was fitted on do not have (levels: {levels}).",
                    recovery_hint=f"Use one of the fitted levels of {c!r}.",
                    diagnostics={"column": c, "levels": levels, "new": new},
                )
            parts += [np.asarray(v == lv, dtype=float)[:, None] for lv in levels[1:]]
        if not parts:
            return np.zeros((len(frame), 0))
        return np.hstack(parts)


class Root:
    """A node without parents: its value is its own noise."""

    invertible = True

    def __init__(self, node: str, x: pd.Series, kind: str) -> None:
        self.node, self.kind = node, kind
        self.parents: List[str] = []
        if kind == "gaussian":
            if is_label(x):
                raise MethodIncompatibility(
                    f"fit_scm: mechanism 'gaussian' for {node!r}, which holds "
                    "labels.",
                    recovery_hint="Use 'empirical'.",
                )
            self.mean, self.sd = float(x.mean()), float(x.std(ddof=0))
        self.pool = x.to_numpy()

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.kind == "gaussian":
            return np.asarray(rng.normal(self.mean, self.sd, n))
        return np.asarray(self.pool[rng.integers(0, len(self.pool), n)])

    def value(self, parents: pd.DataFrame, noise: np.ndarray) -> np.ndarray:
        return noise

    def noise_of(self, parents: pd.DataFrame, value: np.ndarray) -> np.ndarray:
        return value


class _Linear:
    """Least squares with an intercept."""

    def __init__(self, node: str, names: Sequence[str]) -> None:
        self.node, self.names = node, list(names)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Linear":
        A = np.column_stack([np.ones(len(X)), X])
        coef, _, rank, _ = np.linalg.lstsq(A, y, rcond=1e-10)
        if rank < A.shape[1]:
            raise IdentificationFailure(
                f"fit_scm: the parents of {self.node!r} ({self.names}) are "
                "collinear, so their separate effects are not identified.",
                recovery_hint="Drop one of the parents from the graph, or use "
                "more rows.",
                diagnostics={"node": self.node, "parents": self.names},
            )
        self.intercept, self.coef = float(coef[0]), np.asarray(coef[1:])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.intercept + X @ self.coef)


def _numeric_model(kind: Any, node: str, names: Sequence[str], seed: int) -> Any:
    if not isinstance(kind, str):
        from sklearn.base import clone

        return clone(kind)
    if kind == "linear":
        return _Linear(node, names)
    if kind == "spline":
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler

        return make_pipeline(
            SplineTransformer(n_knots=7, degree=3, extrapolation="linear"),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 3, 13)),
        )
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=8, random_state=seed
    )


class Additive:
    """``x = f(parents) + u``, with ``u`` drawn from the residuals."""

    invertible = True

    def __init__(
        self, node: str, x: pd.Series, parents: pd.DataFrame, kind: Any, seed: int
    ) -> None:
        self.node, self.parents = node, list(parents.columns)
        self.kind = kind if isinstance(kind, str) else type(kind).__name__
        self.encode = Encoder(parents)
        X, y = self.encode(parents), x.to_numpy(dtype=float)
        if len(y) <= X.shape[1] + 1:
            raise DataInsufficient(
                f"fit_scm: {len(y)} rows for the {X.shape[1]} parents of {node!r}.",
                recovery_hint="Use more rows.",
            )
        self.model = _numeric_model(kind, node, self.encode.names, seed).fit(X, y)
        if isinstance(self.model, _Linear):
            residuals = y - self.model.predict(X)
        else:
            # A flexible fit shrinks its own residuals, so the noise comes
            # from five-fold out-of-sample predictions.
            residuals = np.empty(len(y))
            fold = np.random.default_rng(seed).permutation(len(y)) % 5
            for k in range(5):
                m = _numeric_model(kind, node, self.encode.names, seed)
                m.fit(X[fold != k], y[fold != k])
                held = fold == k
                residuals[held] = y[held] - np.asarray(m.predict(X[held])).ravel()
        self.r2 = 1.0 - float(np.var(residuals) / np.var(y)) if np.var(y) > 0 else 0.0
        self.pool = residuals - residuals.mean()

    def mean(self, parents: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self.encode(parents)), dtype=float).ravel()

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.asarray(self.pool[rng.integers(0, len(self.pool), n)])

    def value(self, parents: pd.DataFrame, noise: np.ndarray) -> np.ndarray:
        return np.asarray(self.mean(parents) + np.asarray(noise, dtype=float))

    def noise_of(self, parents: pd.DataFrame, value: np.ndarray) -> np.ndarray:
        return np.asarray(np.asarray(value, dtype=float) - self.mean(parents))


class Classifier:
    """Label with probabilities ``p(parents)``; the noise is uniform and
    picks the level by inverting the cumulative probabilities."""

    invertible = False

    def __init__(
        self, node: str, x: pd.Series, parents: pd.DataFrame, kind: Any, seed: int
    ) -> None:
        self.node, self.parents = node, list(parents.columns)
        self.kind = kind if isinstance(kind, str) else type(kind).__name__
        self.encode = Encoder(parents)
        levels = sorted(pd.unique(x), key=str if is_label(x) else None)
        if len(levels) < 2:
            raise DataInsufficient(
                f"fit_scm: {node!r} has a single level.",
                recovery_hint="Drop the node or give it a numeric mechanism.",
            )
        self.levels = np.array(levels, dtype=object if is_label(x) else float)
        code = x.map({lv: k for k, lv in enumerate(levels)}).to_numpy(dtype=int)
        X = self.encode(parents)
        self._mu, self._sd = X.mean(axis=0), X.std(axis=0)
        self._sd = np.where(self._sd > 0, self._sd, 1.0)
        if not isinstance(kind, str):
            from sklearn.base import clone

            model = clone(kind)
        elif kind == "logit":
            from ..core._sklearn_compat import logistic_regression

            model = logistic_regression(C=np.inf, max_iter=2000, tol=1e-8)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier

            model = HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.05, max_leaf_nodes=8, random_state=seed
            )
        self.model = model.fit((X - self._mu) / self._sd, code)

    def probabilities(self, parents: pd.DataFrame) -> np.ndarray:
        X = (self.encode(parents) - self._mu) / self._sd
        return np.asarray(self.model.predict_proba(X), dtype=float)

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(size=n)

    def value(self, parents: pd.DataFrame, noise: np.ndarray) -> np.ndarray:
        upto = np.cumsum(self.probabilities(parents), axis=1)[:, :-1]
        pick = (np.asarray(noise, dtype=float)[:, None] > upto).sum(axis=1)
        return np.asarray(self.levels[pick])


def build(
    node: str,
    data: pd.DataFrame,
    parents: List[str],
    kind: Optional[Any],
    regressor: Any,
    seed: int,
) -> Any:
    """Fit the mechanism of ``node``; ``kind=None`` picks one by type."""
    x = data[node]
    two_valued = x.nunique() <= 2
    if not parents:
        kind = kind or "empirical"
        if kind not in ROOT_KINDS:
            raise _bad_kind(node, kind, ROOT_KINDS, "has no parents")
        return Root(node, x, kind)
    pa = data[parents]
    if kind is None:
        kind = "logit" if is_label(x) or two_valued else regressor
    if isinstance(kind, str) and kind not in NUMERIC_KINDS + LABEL_KINDS:
        raise _bad_kind(node, kind, NUMERIC_KINDS + LABEL_KINDS, "has parents")
    if kind in LABEL_KINDS if isinstance(kind, str) else hasattr(kind, "predict_proba"):
        return Classifier(node, x, pa, kind, seed)
    if is_label(x):
        raise _bad_kind(node, kind, LABEL_KINDS, "holds labels")
    if not isinstance(kind, str) and not hasattr(kind, "predict"):
        raise _bad_kind(node, kind, NUMERIC_KINDS + LABEL_KINDS, "has parents")
    return Additive(node, x, pa, kind, seed)


def _bad_kind(
    node: str, kind: Any, allowed: Sequence[str], why: str
) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"fit_scm: mechanism {kind!r} does not suit {node!r}, which {why}.",
        recovery_hint=f"Use one of {list(allowed)}"
        + ("." if tuple(allowed) == ROOT_KINDS else " or a scikit-learn estimator."),
        diagnostics={"node": node, "mechanism": repr(kind), "allowed": list(allowed)},
    )


def shapley(value: Callable[[Tuple[int, ...]], Any], k: int) -> List[Any]:
    """Exact Shapley values of a set function over ``k`` players."""
    players = range(k)
    known = {
        S: np.asarray(value(S), dtype=float)
        for size in range(k + 1)
        for S in combinations(players, size)
    }
    out = []
    for j in players:
        total: Any = 0.0
        for S, v in known.items():
            if j in S:
                continue
            weight = factorial(len(S)) * factorial(k - len(S) - 1) / factorial(k)
            total = total + weight * (known[tuple(sorted((*S, j)))] - v)
        out.append(total)
    return out


def two_sided_tail(u: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Two-sided tail probability of each ``u`` among ``pool`` and itself,
    ties counted half on each side."""
    pool = np.sort(pool)
    below = np.searchsorted(pool, u, side="left")
    upto = np.searchsorted(pool, u, side="right")
    equal = upto - below + 1.0
    low = below + 0.5 * equal
    high = pool.size - upto + 0.5 * equal
    return np.asarray(2.0 * np.minimum(low, high) / (pool.size + 1.0))


def noise_quantile(m: Any, u: np.ndarray) -> np.ndarray:
    """Noise of mechanism ``m`` at the uniform draws ``u``."""
    if isinstance(m, Classifier):
        return u
    if m.kind == "gaussian":
        return np.asarray(stats.norm.ppf(u, m.mean, m.sd))
    pool = np.asarray(m.pool)
    try:
        pool = np.sort(pool)
    except TypeError:
        pool = np.array(sorted(pool, key=str), dtype=object)
    return np.asarray(pool[np.minimum((u * pool.size).astype(int), pool.size - 1)])
