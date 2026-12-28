"""Pieces shared by the targeted estimators of one mean at a time.

``sp.tmle(estimand='TSM')``, ``sp.optimal_rule``, ``sp.tmle_shift`` and
``sp.survival_tmle`` each reduce to: scale the outcome to [0, 1], truncate an
initial prediction, and move it along ``logit q + eps H`` until the weighted
residuals times ``H`` sum to zero.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.special import expit, logit

from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility


class OutcomeScale:
    """The affine map of the outcome to [0, 1] (the identity if 0/1)."""

    def __init__(self, y: np.ndarray, bound: float = 1e-5) -> None:
        self.binary = bool(np.isin(y, (0.0, 1.0)).all())
        self.lo = 0.0 if self.binary else float(y.min())
        self.span = 1.0 if self.binary else float(np.ptp(y)) or 1.0
        self.bound = bound

    def down(self, v: np.ndarray) -> np.ndarray:
        return np.asarray((v - self.lo) / self.span)

    def up(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(v * self.span + self.lo)

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, self.bound, 1.0 - self.bound)


def solve_epsilon(
    y: np.ndarray, q: np.ndarray, H: np.ndarray, w: np.ndarray, function: str
) -> float:
    """``eps`` with ``sum w H (y - expit(logit q + eps H)) = 0``."""
    off = logit(q)
    if not np.isfinite(w * H).all():
        raise DataInsufficient(
            f"{function}: a treatment density or probability of zero at an "
            "observed row makes its weight infinite.",
            recovery_hint="Trim the weights, bound the probabilities, or use a "
            "smaller shift.",
        )
    size = max(1.0, float(np.max(np.abs(H))))

    def score(eps: float) -> float:
        with np.errstate(over="ignore"):
            return float(np.sum(w * H * (y - expit(off + eps * H))))

    eps = 0.0
    with np.errstate(over="ignore"):
        for _ in range(200):
            p = expit(off + eps * H)
            info = float(np.sum(w * H * H * p * (1 - p)))
            if info < 1e-300:
                break
            step = float(np.sum(w * H * (y - p))) / info
            eps += float(np.clip(step, -10 / size, 10 / size))
            if abs(step) * size < 1e-12:
                return eps
    # One extreme clever covariate makes the steps above tiny. The score falls
    # in eps, so bracket its zero, doubling away from zero, and search there.
    at0 = score(0.0)
    if at0 == 0.0:
        return 0.0
    near, far = 0.0, float(np.sign(at0)) / size
    while score(far) * at0 > 0 and abs(far) < 1e6:
        near, far = far, 2 * far
    if score(far) * at0 <= 0:
        from scipy.optimize import brentq

        return float(brentq(score, near, far, xtol=1e-300, rtol=1e-15, maxiter=500))
    warnings.warn(
        AssumptionWarning(
            f"{function}: the targeting step did not solve its score "
            f"equation (sum {score(eps):.3g}).",
            recovery_hint="Check overlap, or raise the probability bound.",
            diagnostics={"score": score(eps)},
        ),
        stacklevel=3,
    )
    return eps


def move(q: np.ndarray, eps: float, H: Any) -> np.ndarray:
    return np.asarray(expit(logit(q) + eps * H))


def fold_splits(
    folds: Optional[np.ndarray], n: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(training rows, prediction rows) per fold; all rows without folds."""
    if folds is None:
        rows = np.arange(n)
        return [(rows, rows)]
    return [
        (np.flatnonzero(folds != k), np.flatnonzero(folds == k))
        for k in np.unique(folds)
    ]


def draw_folds(
    n: int,
    k: int,
    seed: int,
    strata: Optional[np.ndarray] = None,
    cluster: Optional[np.ndarray] = None,
    function: str = "tmle",
) -> Optional[np.ndarray]:
    """Random folds, balanced within strata; whole clusters stay together."""
    if k <= 1:
        return None
    rng = np.random.default_rng(seed)
    if cluster is not None:
        G = int(cluster.max()) + 1
        if G < k:
            raise MethodIncompatibility(
                f"{function}: {G} clusters cannot fill {k} folds.",
                recovery_hint="Lower the number of folds.",
            )
        of = np.arange(G) % k
        rng.shuffle(of)
        return np.asarray(of[cluster])
    out = np.empty(n, dtype=int)
    codes = np.zeros(n, dtype=int) if strata is None else strata
    start = 0
    for s in np.unique(codes):
        idx = np.flatnonzero(codes == s)
        rng.shuffle(idx)
        out[idx] = (start + np.arange(len(idx))) % k
        start += len(idx)
    return out


def super_learner_fit(
    library: Any,
    X: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray],
    task: str,
    n_folds: int,
    seed: int,
    fold_indices: Optional[np.ndarray] = None,
) -> Any:
    """A fitted Super Learner, or the fitted learner when one is given.

    ``library`` is ``None`` (default library), a list, or a single estimator
    with ``fit`` / ``predict``.
    """
    from .super_learner import SuperLearner

    if library is not None:
        library = list(library) if isinstance(library, (list, tuple)) else [library]
    sl = SuperLearner(
        library=library,
        n_folds=n_folds,
        task=task,
        random_state=seed,
        fold_indices=fold_indices,
    )
    with warnings.catch_warnings():
        from sklearn.exceptions import ConvergenceWarning

        warnings.simplefilter("ignore", ConvergenceWarning)
        sl.fit(X, y, sample_weight=w)
    return sl


# ---------------------------------------------------------------- learners


def default_library(task: str, seed: int, n: int) -> List[Any]:
    """A linear model, boosted trees and the mean: a short, varied library.

    The estimators that cross-fit several nuisances refit their learners many
    times; the full default library of ``sp.super_learner`` has a forest.
    Below 3,000 rows the exact trees are faster than the histogram ones.
    """
    from sklearn import ensemble
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.linear_model import LinearRegression

    from ..core._unit_learners import logit_learner, tree_units

    kind = "Classifier" if task == "classification" else "Regressor"
    trees: Any
    if n < 3000:
        trees = tree_units(
            getattr(ensemble, f"GradientBoosting{kind}")(
                n_estimators=60, max_depth=3, random_state=seed
            )
        )
    else:
        trees = getattr(ensemble, f"HistGradientBoosting{kind}")(
            max_iter=60, max_leaf_nodes=8, random_state=seed
        )
    if task == "classification":
        return [
            logit_learner(),
            trees,
            DummyClassifier(strategy="prior", random_state=0),
        ]
    return [LinearRegression(), trees, DummyRegressor()]


def fit_learner(
    learner: Any,
    X: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray],
    task: str,
    seed: int,
    n_folds: int = 5,
    function: str = "tmle",
    fold_indices: Optional[np.ndarray] = None,
) -> Any:
    """Fit a nuisance and return its prediction function ``X -> vector``.

    ``learner``: ``None`` (Super Learner over :func:`default_library`),
    ``'linear'`` (OLS, or a maximum-likelihood logit), a list (Super Learner
    over it) or one scikit-learn estimator. A classifier is asked for
    ``P(y = 1)``; a regressor may also be used for a 0/1 outcome.
    """
    if isinstance(learner, str):
        if learner != "linear":
            raise MethodIncompatibility(
                f"{function}: unknown learner {learner!r}.",
                recovery_hint="Use 'linear', an estimator, a list of estimators, "
                "or None for the default Super Learner.",
            )
        return _linear(X, y, w, task)
    if learner is not None and not isinstance(learner, (list, tuple)):
        from sklearn.base import clone

        from ..core._learners import positive_class_proba
        from ._sl_tools import fit_one

        m = clone(learner)
        fit_one(m, X, y, w)
        if task == "classification" and hasattr(m, "predict_proba"):
            return lambda Z: np.asarray(
                positive_class_proba(m, Z, context=function), dtype=float
            )
        return lambda Z: np.asarray(m.predict(Z), dtype=float).ravel()
    library = default_library(task, seed, len(y)) if learner is None else list(learner)
    return super_learner_fit(
        library, X, y, w, task, n_folds, seed, fold_indices
    ).predict


def _linear(X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray], task: str) -> Any:
    """OLS or logit on the columns and a constant, by least squares steps."""
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 1e-10 * np.maximum(np.abs(mu), 1e-300), sd, np.inf)

    def design(Z: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(Z)), (Z - mu) / sd])

    D = design(X)
    w = np.ones(len(y)) if w is None else w
    root = np.sqrt(w)[:, None]
    if task != "classification":
        b = np.linalg.lstsq(D * root, y * root[:, 0], rcond=1e-10)[0]
        return lambda Z: design(Z) @ b
    b = np.zeros(D.shape[1])
    for _ in range(100):
        p = expit(D @ b)
        v = np.maximum(w * p * (1 - p), 1e-12)
        s = np.sqrt(v)
        step = np.linalg.lstsq(D * s[:, None], w * (y - p) / s, rcond=1e-10)[0]
        size = float(np.max(np.abs(step)))
        b = b + step * min(1.0, 8.0 / size if size > 0 else 1.0)
        if size < 1e-10 or float(np.max(np.abs(b))) > 40:  # converged, or separated
            break
    return lambda Z: np.asarray(expit(design(Z) @ b))
