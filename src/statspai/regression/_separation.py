"""Separation in the multinomial, ordered and conditional logit models.

The log likelihoods of these models are concave and bounded by zero. They
have no finite maximiser exactly when some direction ``d`` of the parameter
space can be followed for ever without lowering the likelihood of any
observation and raising it for at least one. Each observation contributes
linear inequalities ``a'd >= 0`` for such a direction:

* multinomial logit: the index of the chosen category grows at least as
  fast as that of every other one, ``x_i'(d_y - d_j) >= 0``;
* ordered models: the interval of the observed category does not shrink from
  either side, ``dkappa_y - x_i'd >= 0`` and ``x_i'd - dkappa_{y-1} >= 0``;
* conditional logit: in each group the index of every positive outcome grows
  at least as fast as that of every negative one.

The binary case is the familiar complete and quasi-complete separation;
``logit_probit._separating_direction`` handles it for the binary
models. The directions form a cone. A linear program finds a member of it,
and the program is repeated on the rows not yet strictly satisfied until none
is left. The rows that stay at zero have finite linear predictors, and a
coefficient has a finite estimate exactly when those rows identify it: when
its coordinate vanishes on their null space.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from .._default_change import external_stacklevel
from ..exceptions import ConvergenceWarning
from ..exceptions import warn as _sp_warn

# non-zeros of the constraint matrix beyond which the program is not run
_MAX_NNZ = 5_000_000
# rows the linear program starts from, and adds at a time
_BLOCK = 2_000
# a direction whose information (per unit of the regressors' largest value)
# is below this has a standard error above 30: the fit stops there only when
# the likelihood is flat, by separation or by near-collinearity
_FLAT_INFORMATION = 1e-3


def _scaled_curvature(information: np.ndarray, scale: np.ndarray) -> float:
    """Smallest eigenvalue of the information in scale-free units."""
    info = np.asarray(information, dtype=float) / np.outer(scale, scale)
    if not np.all(np.isfinite(info)):
        return 0.0
    return float(np.linalg.eigvalsh((info + info.T) / 2.0)[0])


def _maximise(
    A: sparse.csr_matrix, objective: np.ndarray, bound: np.ndarray, active: np.ndarray
) -> Optional[np.ndarray]:
    """``argmax objective'd`` subject to ``A d >= 0`` in the box, by adding the
    violated rows to the ``active`` ones (updated in place) until none is."""
    from scipy.optimize import linprog

    while True:
        rows = np.flatnonzero(active)
        try:
            sol = linprog(
                -objective,
                A_ub=-A[rows],
                b_ub=np.zeros(len(rows)),
                bounds=np.column_stack([-bound, bound]),
                method="highs",
                options={"primal_feasibility_tolerance": 1e-10},
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        if sol.status != 0 or sol.x is None:
            return None
        slack = np.asarray(A @ sol.x).ravel()
        # A direction that violates a row by the solver's tolerance could gain
        # on others in an ill-conditioned problem without being a member of
        # the cone; a row counts as strict only at 1e-6, far above this.
        if slack[rows].min(initial=0.0) < -1e-9:
            return None
        short = np.flatnonzero(slack < -1e-9)
        if len(short) == 0:
            return np.asarray(sol.x, dtype=float)
        if len(short) > _BLOCK:
            short = short[np.argpartition(slack[short], _BLOCK)[:_BLOCK]]
        active[short] = True


def _strict_rows(A: sparse.csr_matrix, bound: np.ndarray) -> Optional[np.ndarray]:
    """Rows that some member of the cone ``A d >= 0`` satisfies strictly, or
    ``None`` when the solver failed."""
    m, q = A.shape
    strict = np.zeros(m, dtype=bool)
    active = np.zeros(m, dtype=bool)
    active[np.linspace(0, m - 1, min(m, _BLOCK)).astype(int)] = True
    for _ in range(q + 1):
        objective = np.asarray(A[~strict].sum(axis=0), dtype=float).ravel()
        d = _maximise(A, objective, bound, active)
        if d is None:
            return None
        new = (np.asarray(A @ d).ravel() > 1e-6) & ~strict
        strict |= new
        if not np.any(new) or np.all(strict):
            break
    return strict


def find_separation(
    rows: sparse.spmatrix,
    n_params: int,
    group: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Decide whether the inequalities ``rows @ d >= 0`` allow a direction.

    Parameters
    ----------
    rows : sparse matrix, (m, n_params) or (m, n_params + G)
        One inequality per row. The columns after the first ``n_params`` are
        thresholds, one per group (see ``conditional_rows``).
    n_params : int
    group : array, optional
        For rows with a threshold, its number; -1 for the others.

    Returns
    -------
    dict or None
        ``None``: not decided (too large, or the solver failed). Otherwise
        ``separated`` (bool), ``unbounded`` (mask of the parameters without a
        finite estimate) and ``strict`` (mask of the rows whose likelihood
        contribution has no finite maximiser).
    """
    A = sparse.csr_matrix(rows, dtype=float)
    A.eliminate_zeros()
    if A.nnz > _MAX_NNZ or not np.all(np.isfinite(A.data)):
        return None
    top = np.asarray(abs(A).max(axis=0).todense(), dtype=float).ravel()
    scale = np.where(top > 0, top, 1.0)
    scale[n_params:] = 1.0
    A = A @ sparse.diags(1.0 / scale)
    # |x'd| <= n_params on the unit box, so the thresholds need no more
    bound = np.ones(A.shape[1])
    bound[n_params:] = n_params
    strict = _strict_rows(A, bound)
    if strict is None:
        return None
    unbounded = np.zeros(n_params, dtype=bool)
    if not np.any(strict):
        return {"separated": False, "unbounded": unbounded, "strict": strict}
    held = np.asarray(A[~strict][:, :n_params].todense(), dtype=float)
    if group is not None and held.shape[0]:
        # the held rows of a group share one threshold: x_a'd = t = x_b'd, so
        # what they pin down is the differences between their regressors
        g = np.asarray(group)[~strict]
        sign = np.asarray(A[~strict][:, n_params:].sum(axis=1)).ravel()
        for label in np.unique(g[g >= 0]):
            here = g == label
            x = -held[here] * sign[here][:, None]
            held[here] = x - x[0]
    if held.shape[0] == 0:
        unbounded[:] = True
    else:
        gram = held.T @ held
        values, vectors = np.linalg.eigh(gram)
        null = vectors[:, values <= 1e-10 * max(float(values[-1]), 1e-300)]
        unbounded = np.max(np.abs(null), axis=1, initial=0.0) > 1e-6
    return {"separated": True, "unbounded": unbounded, "strict": strict}


def multinomial_rows(
    X: np.ndarray, y_idx: np.ndarray, n_cats: int, base: int
) -> sparse.csr_matrix:
    """``x_i'(d_y - d_j) >= 0`` for every category ``j`` other than ``y_i``.
    Parameters stack the coefficients of each non-base category."""
    n = X.shape[0]
    non_base = [j for j in range(n_cats) if j != base]
    column = {j: a for a, j in enumerate(non_base)}
    blocks = []
    for own in range(n_cats):
        Xo = sparse.csr_matrix(X[y_idx == own])
        if Xo.shape[0] == 0:
            continue
        zero = sparse.csr_matrix(Xo.shape)
        for other in range(n_cats):
            if other == own:
                continue
            line: List[Any] = [zero] * len(non_base)
            if own != base:
                line[column[own]] = Xo
            if other != base:
                line[column[other]] = -Xo
            blocks.append(sparse.hstack(line, format="csr"))
    assert n > 0
    return sparse.vstack(blocks, format="csr")


def ordered_rows(X: np.ndarray, y_idx: np.ndarray, n_cats: int) -> sparse.csr_matrix:
    """The two sides of each observation's interval; parameters are
    ``(beta, kappa_1 .. kappa_{J-1})``."""
    n_cuts = n_cats - 1

    def side(mask: np.ndarray, cut: np.ndarray, sign: float) -> sparse.csr_matrix:
        m = int(mask.sum())
        K = sparse.csr_matrix(
            (np.full(m, sign), (np.arange(m), cut[mask])), shape=(m, n_cuts)
        )
        return sparse.hstack([sparse.csr_matrix(-sign * X[mask]), K], format="csr")

    upper = side(y_idx < n_cuts, y_idx, 1.0)
    lower = side(y_idx > 0, y_idx - 1, -1.0)
    return sparse.vstack([upper, lower], format="csr")


def conditional_rows(
    X: np.ndarray, positive: np.ndarray, codes: np.ndarray
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """``x_a'd >= t_g >= x_b'd`` for the positives ``a`` and negatives ``b`` of
    group ``g``. The threshold ``t_g`` stands for the pairs, of which a group
    with ``k`` positives has ``k (n - k)``. Returns the rows and the threshold
    each belongs to."""
    g = np.unique(codes, return_inverse=True)[1]
    sign = np.where(positive, 1.0, -1.0)
    n = len(g)
    T = sparse.csr_matrix((-sign, (np.arange(n), g)), shape=(n, int(g.max()) + 1))
    A = sparse.hstack([sparse.csr_matrix(X * sign[:, None]), T], format="csr")
    return A, g


def check_separation(
    who: str,
    names: Sequence[str],
    information: np.ndarray,
    scale: np.ndarray,
    build: Any,
    restriction: Optional[np.ndarray] = None,
) -> Tuple[Optional[str], List[str]]:
    """Warn when coefficients have no finite maximum-likelihood estimate.

    Parameters
    ----------
    who : str
        Function name for the message.
    names : sequence of str
        Parameter labels.
    information : (q, q) array
        Observed information at the reported estimate, in the parameters that
        were maximised over.
    scale : (q,) array
        Largest absolute value of the regressor behind each parameter.
    build : callable
        Returns ``(rows, group)`` for :func:`find_separation`. Called only
        when the information is nearly flat in some direction, which it is at
        the point where the iterations stop on separated data.
    restriction : (p, q) array, optional
        ``theta = b0 + restriction @ g`` for a fit under linear constraints.

    Returns
    -------
    (verdict, terms)
        ``"complete"``, ``"quasi-complete"``, ``"suspected"`` (flat, not
        decided) or ``None``, and the labels without a finite estimate.
    """
    if _scaled_curvature(information, scale) > _FLAT_INFORMATION:
        return None, []
    rows, group = build()
    p = len(names)
    if restriction is not None:
        rows = sparse.csr_matrix(rows @ sparse.csr_matrix(restriction))
        p = restriction.shape[1]
    found = find_separation(rows, p, group)
    if found is None:
        _sp_warn(
            ConvergenceWarning,
            f"{who}: the likelihood is nearly flat in some direction at the "
            "reported estimates. Either a regressor (nearly) perfectly "
            "predicts an outcome and its coefficient has no finite estimate, "
            "or the regressors are nearly collinear; the check that tells "
            "the two apart was not run on a problem of this size.",
            recovery_hint="Look for very large coefficients with very large "
            "standard errors and tabulate those regressors against the outcome.",
            diagnostics={"separation": "suspected"},
            stacklevel=external_stacklevel() + 1,
        )
        return "suspected", []
    if not found["separated"]:
        return None, []
    unbounded = found["unbounded"]
    if restriction is not None:
        # a coefficient moves when any unbounded free parameter enters it
        unbounded = np.any(np.abs(restriction[:, unbounded]) > 1e-12, axis=1)
    terms = [str(v) for v, u in zip(names, unbounded) if u]
    complete = bool(np.all(found["strict"]))
    if complete:
        text = (
            f"{who}: complete separation. A linear combination of the "
            "regressors predicts every outcome, so no coefficient has a finite "
            "estimate. The reported numbers are where the iterations stopped; "
            "do not interpret them."
        )
    else:
        text = (
            f"{who}: the fit has converged but the coefficient(s) on {terms} "
            "have no finite estimate: the regressor(s) perfectly predict an "
            "outcome for part of the sample (quasi-complete separation). The "
            "listed values and their standard errors are where the iterations "
            "stopped; do not interpret them. The other coefficients and their "
            "standard errors do not depend on where that was."
        )
    _sp_warn(
        ConvergenceWarning,
        text,
        recovery_hint="Drop the listed regressor(s) together with the "
        "observations they predict, or merge sparse categories.",
        diagnostics={
            "separation": "complete" if complete else "quasi-complete",
            "separated_terms": terms,
        },
        stacklevel=external_stacklevel() + 1,
    )
    return ("complete" if complete else "quasi-complete"), terms


def binary_rows(X: np.ndarray, share: np.ndarray) -> sparse.csr_matrix:
    """``x_i'd >= 0`` where some trial succeeded and ``x_i'd <= 0`` where some
    failed; ``share`` is the 0/1 outcome or the share of successes."""
    return sparse.csr_matrix(np.vstack([X[share > 0], -X[share < 1]]))


def check_binary_separation(
    who: str,
    names: Sequence[str],
    X: np.ndarray,
    share: np.ndarray,
    prob: np.ndarray,
) -> Tuple[Optional[str], List[str]]:
    """:func:`check_separation` for a binary model that is monotone in an
    index ``x'b``; ``prob`` holds the fitted probabilities.

    Random effects and working correlations do not matter for whether the
    estimates are finite: the direction that raises the likelihood of every
    row does so at any value of the random effect.
    """
    weight = prob * (1.0 - prob)
    top = np.max(np.abs(X), axis=0)
    return check_separation(
        who,
        names,
        (X * weight[:, None]).T @ X,
        np.where(top > 0, top, 1.0),
        lambda: (binary_rows(X, share), None),
    )
