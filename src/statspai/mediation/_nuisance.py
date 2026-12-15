"""Nuisance functions of the multiply robust mediation estimators.

Two kinds of fit behind one interface: the linear and logit working models of
Stata ``cmed mr`` / R ``cmedR``, fitted on all rows, and scikit-learn style
learners, cross-fitted. Every function below returns predictions for all
rows; with folds, each row is predicted by models that did not see it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..core._learners import clone_learner, positive_class_proba
from ..core._validate import validate_fold_indices
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _med_core as mc


@dataclass
class Plan:
    """What is fitted, and on which rows."""

    fn: str
    interaction: bool
    cxd: List[int]
    cxm: List[int]
    outcome_model: str
    outcome_learner: Any
    treat_learner: Any
    confounder_learner: Any
    nested_learner: Any
    bounds: Optional[Tuple[float, float]]
    nested_folds: int
    folds: Optional[np.ndarray]
    seed: int

    def splits(self, n: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """(training rows, prediction rows) of each fold."""
        if self.folds is None:
            rows = np.arange(n)
            return [(rows, rows)]
        return [
            (np.flatnonzero(self.folds != k), np.flatnonzero(self.folds == k))
            for k in np.unique(self.folds)
        ]


def make_folds(
    md: mc.MedData, n_folds: int, fold_indices: Optional[np.ndarray], seed: int, fn: str
) -> Optional[np.ndarray]:
    """Fold ids by treatment arm (whole clusters stay together)."""
    if fold_indices is not None:
        f = fold_indices[md.index]
        if len(np.unique(f)) < 2:
            raise MethodIncompatibility(
                f"{fn}: fold_indices must hold two or more folds.",
                recovery_hint="Assign rows to folds 0, 1, ..., K-1.",
            )
        return np.asarray(f)
    if n_folds <= 1:
        return None
    rng = np.random.default_rng(seed)
    if md.cluster is not None:
        G = int(md.cluster.max()) + 1
        if G < n_folds:
            raise DataInsufficient(
                f"{fn}: {G} clusters cannot fill {n_folds} folds.",
                recovery_hint="Lower n_folds.",
            )
        of = np.arange(G) % n_folds
        rng.shuffle(of)
        return np.asarray(of[md.cluster])
    out = np.empty(md.n, dtype=int)
    start = 0
    for a in (0.0, 1.0):
        idx = np.flatnonzero(md.d == a)
        if len(idx) < n_folds:
            raise DataInsufficient(
                f"{fn}: an arm has {len(idx)} rows for {n_folds} folds.",
                recovery_hint="Lower n_folds.",
            )
        rng.shuffle(idx)
        out[idx] = (start + np.arange(len(idx))) % n_folds
        start += len(idx)
    return out


def nested_default(outcome_learner: Any, nested_learner: Any, fn: str) -> Any:
    """The learner of the nested regression, whose response is continuous."""
    if outcome_learner is None or nested_learner is not None:
        return nested_learner
    if is_classifier_like(outcome_learner):
        raise MethodIncompatibility(
            f"{fn}: the nested regression has a continuous response, so a "
            "classifier outcome_learner needs a regressor for it.",
            recovery_hint="Pass nested_learner=, e.g. the regressor of the "
            "same family.",
        )
    return outcome_learner


def resolve_folds(
    md: mc.MedData,
    n_input: int,
    n_folds: Optional[int],
    fold_indices: Any,
    any_learner: bool,
    seed: int,
    fn: str,
) -> Optional[np.ndarray]:
    """The folds of a call: given, drawn, or none (working models only)."""
    user = None
    if fold_indices is not None:
        keep = np.zeros(n_input, dtype=bool)
        keep[md.index] = True
        validate_fold_indices(fold_indices, n_input, context=fn, keep=keep)
        user = np.asarray(fold_indices).astype(int)
    K = (5 if any_learner else 1) if n_folds is None else int(n_folds)
    if K < 1:
        raise MethodIncompatibility(f"{fn}: n_folds must be at least 1.")
    return make_folds(md, K, user, seed, fn)


def cons(*blocks: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(blocks[0]))] + list(blocks))


def fit_learner(
    learner: Any, X: np.ndarray, y: np.ndarray, w: np.ndarray, fn: str = "mediation"
) -> Any:
    model = clone_learner(learner)
    if np.ptp(w) <= 1e-12:
        model.fit(X, y)
        return model
    try:
        model.fit(X, y, sample_weight=w)
    except TypeError as exc:
        raise MethodIncompatibility(
            f"{fn}: {type(model).__name__}.fit does not accept "
            "sample_weight, so it cannot be used with weights=.",
            recovery_hint="Use a learner that accepts sample_weight.",
        ) from exc
    return model


def predict_learner(model: Any, X: np.ndarray, binary: bool) -> np.ndarray:
    if binary and hasattr(model, "predict_proba"):
        return positive_class_proba(model, X, context="mediation")
    return np.asarray(model.predict(X), dtype=float).ravel()


def is_classifier_like(learner: Any) -> bool:
    """A learner whose ``predict`` returns class labels."""
    kind = getattr(learner, "_estimator_type", None)
    if kind is not None:
        return bool(kind == "classifier")
    return hasattr(learner, "predict_proba")


def prob(
    md: mc.MedData,
    X: np.ndarray,
    pl: Plan,
    v: Optional[np.ndarray] = None,
    X_at: Optional[np.ndarray] = None,
    arm: Optional[float] = None,
    learner: Any = None,
    inner: bool = False,
) -> List[np.ndarray]:
    """``P(v = 1 | X)`` at ``X_at``, one full-length vector per fold.

    ``v`` is the treatment by default. Entry ``k`` holds, at the rows of
    fold ``k``, predictions of the model fitted on the other folds; at its
    training rows, the values the nested regressions use (in-sample for a
    logit, from inner folds for a learner if ``inner``). ``arm`` limits the
    fitting rows to one treatment arm.
    """
    v = md.d if v is None else v
    X_at = X if X_at is None else X_at
    use = np.ones(md.n, dtype=bool) if arm is None else md.d == arm
    rng = np.random.default_rng(pl.seed + 2)
    out = []
    for tr, te in pl.splits(md.n):
        val = np.empty(md.n)
        if learner is None:
            rows = tr[use[tr]]
            D = cons(X)
            b = mc.logit_fit(D[rows], v[rows], md.w[rows])
            val = mc.expit(cons(X_at) @ b)
        else:
            rows = tr[use[tr]]
            mod = fit_learner(learner, X[rows], v[rows], md.w[rows])
            val = predict_learner(mod, X_at, True)
            if inner and pl.nested_folds > 1:
                part = np.arange(len(tr)) % pl.nested_folds
                rng.shuffle(part)
                for k in range(pl.nested_folds):
                    rows = tr[part != k]
                    rows = rows[use[rows]]
                    mod = fit_learner(learner, X[rows], v[rows], md.w[rows])
                    hit = tr[part == k]
                    val[hit] = predict_learner(mod, X_at[hit], True)
        out.append(bounded(val, pl.bounds))
    return out


def held_out(md: mc.MedData, pl: Plan, preds: List[np.ndarray]) -> np.ndarray:
    """Each row's value from the model that did not see it."""
    out = np.empty(md.n)
    for (_, te), v in zip(pl.splits(md.n), preds):
        out[te] = v[te]
    return out


def bounded(p: np.ndarray, bounds: Optional[Tuple[float, float]]) -> np.ndarray:
    return p if bounds is None else np.clip(p, bounds[0], bounds[1])


class Outcome:
    """``mu(a, M, L, C)`` at every row for both arms, plus its training-row
    values, which are the responses of the nested regressions.

    Parametric: one regression on all training rows. Learner: one fit per
    arm; the training-row values come from ``nested_folds`` inner folds, so
    the nested regression is not fitted to an overfitted response.
    """

    def __init__(
        self,
        md: mc.MedData,
        M: np.ndarray,
        pl: Plan,
        L: Optional[np.ndarray] = None,
    ) -> None:
        self.md, self.M, self.pl = md, M, pl
        self.L = np.zeros((md.n, 0)) if L is None else L
        self.splits = pl.splits(md.n)
        self.coef: List[np.ndarray] = []
        self.models: List[Dict[float, Any]] = []
        self.binary = bool(np.isin(md.y, (0.0, 1.0)).all())
        w = md.w
        if pl.outcome_learner is None:
            X = self.design(md.d, M, self.L)
            mc.check_rank(X, "outcome model", pl.fn)
            for tr, _ in self.splits:
                if pl.outcome_model == "logit":
                    self.coef.append(mc.logit_fit(X[tr], md.y[tr], w[tr]))
                else:
                    self.coef.append(mc.wls(X[tr], md.y[tr], w[tr]))
            return
        F = np.column_stack([M, self.L, md.C])
        rng = np.random.default_rng(pl.seed + 1)
        self.inner: List[Dict[float, np.ndarray]] = []
        for tr, _ in self.splits:
            fits: Dict[float, Any] = {}
            inner: Dict[float, np.ndarray] = {}
            part = np.arange(len(tr)) % max(pl.nested_folds, 1)
            rng.shuffle(part)
            for a in (0.0, 1.0):
                arm = tr[md.d[tr] == a]
                fits[a] = fit_learner(pl.outcome_learner, F[arm], md.y[arm], w[arm])
                val = np.empty(len(tr))
                if pl.nested_folds <= 1:
                    val = predict_learner(fits[a], F[tr], self.binary)
                else:
                    for k in range(pl.nested_folds):
                        out_ = tr[part != k]
                        out_ = out_[md.d[out_] == a]
                        mod = fit_learner(
                            pl.outcome_learner, F[out_], md.y[out_], w[out_]
                        )
                        hit = part == k
                        val[hit] = predict_learner(mod, F[tr[hit]], self.binary)
                inner[a] = val
            self.models.append(fits)
            self.inner.append(inner)

    def design(self, d: Any, M: np.ndarray, L: np.ndarray) -> np.ndarray:
        pl, C = self.pl, self.md.C
        d = np.broadcast_to(d, (self.md.n,)).astype(float)[:, None]
        cols = [d, M, L, C]
        if pl.interaction:
            cols.append(d * M)
        cols += [d * C[:, pl.cxd], mc.products(M, C[:, pl.cxm])]
        return cons(*cols)

    def __call__(self, a: float, M: Any = None, L: Any = None) -> List[np.ndarray]:
        """One full-length prediction per fold model, at treatment ``a``."""
        M = self.M if M is None else np.broadcast_to(M, self.M.shape).astype(float)
        L = self.L if L is None else np.broadcast_to(L, self.L.shape).astype(float)
        if self.pl.outcome_learner is None:
            X = self.design(a, M, L)
            link: Callable[[Any], Any] = (
                mc.expit if self.pl.outcome_model == "logit" else (lambda z: z)
            )
            return [link(X @ b) for b in self.coef]
        F = np.column_stack([M, L, self.md.C])
        return [predict_learner(f[a], F, self.binary) for f in self.models]

    def training(self, k: int, a: float, preds: List[np.ndarray]) -> np.ndarray:
        """Response of the nested regression on the training rows of fold k."""
        if self.pl.outcome_learner is None:
            return np.asarray(preds[k][self.splits[k][0]])
        return self.inner[k][a]


def nested(
    md: mc.MedData,
    pl: Plan,
    response: Callable[[int], np.ndarray],
    arm: float,
    X_extra: Optional[np.ndarray] = None,
    at_extra: Optional[List[np.ndarray]] = None,
    fractional: bool = False,
) -> List[np.ndarray]:
    """``E[response | D = arm, (extra,) C]`` at every row.

    ``response(k)`` is the response on the training rows of fold ``k``.
    ``X_extra`` adds regressors observed after the treatment; the prediction
    is returned once per entry of ``at_extra`` (the values to set them to).
    The working models are pooled over the arms with a treatment term, as in
    ``cmedR``; a learner is fitted inside the arm.
    """
    none = np.zeros((md.n, 0))
    E = none if X_extra is None else X_extra
    at = [E] if at_extra is None else at_extra
    out = [np.empty(md.n) for _ in at]
    d = md.d[:, None]
    for k, (tr, te) in enumerate(pl.splits(md.n)):
        r = response(k)
        if pl.outcome_learner is None:
            X = cons(d, E, md.C, d * md.C[:, pl.cxd])
            if fractional:
                b = mc.logit_fit(X[tr], r, md.w[tr])
            else:
                b = mc.wls(X[tr], r, md.w[tr])
            for j, e in enumerate(at):
                one = np.full((md.n, 1), arm)
                Xa = cons(one, e, md.C, one * md.C[:, pl.cxd])[te]
                out[j][te] = mc.expit(Xa @ b) if fractional else Xa @ b
        else:
            own = md.d[tr] == arm
            rows = tr[own]
            F = np.column_stack([E, md.C])
            if F.shape[1] == 0:
                for j in range(len(at)):
                    out[j][te] = mc.wmean(r[own], md.w[rows])
                continue
            mod = fit_learner(pl.nested_learner, F[rows], r[own], md.w[rows])
            for j, e in enumerate(at):
                Fa = np.column_stack([e, md.C])[te]
                out[j][te] = predict_learner(mod, Fa, False)
    return out
