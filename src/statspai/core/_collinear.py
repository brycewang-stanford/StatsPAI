"""Omitting perfectly collinear regressors before a likelihood is maximised.

A rank-deficient design has no unique maximum-likelihood estimate: the
likelihood is flat along the dependent direction. Newton iterations then
stop wherever the pseudo-inverse or the step tolerance leaves them, and
the "estimates" and their standard errors (zero, 1e6 or ``nan``) mean
nothing. The estimators that call :func:`drop_collinear` instead omit the
later member of each dependent set, as Stata does, and say so.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._linalg import lstsq as _lstsq

#: a column is dependent when less than this share of its length is left
#: after projecting on the columns kept before it
_TOL = 1e-9

#: Stata's share, of squared length: a column 3e-5 of its length away from
#: the others is already omitted there
_STATA_TOL = 1e-9

_INTERCEPTS = ("Intercept", "_cons", "const", "(Intercept)")


def independent_columns(
    X: np.ndarray,
    names: Sequence[str],
    order: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[Dict[str, str]]]:
    """Columns that add information, scanned in ``order``.

    Returns the positions to keep (in the original column order) and one
    ``{'variable', 'reason'}`` record per omitted column. The intercept is
    scanned first whatever the order, so it is never the one omitted; the
    later member of a dependent set goes.
    """
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    labels = [str(n) for n in names]
    if k == 0:
        return [], []
    scan = list(range(k)) if order is None else [int(j) for j in order]
    first = [j for j in scan if labels[j] in _INTERCEPTS]
    return _scan_in_order(X, labels, first + [j for j in scan if j not in first])


def _scan_in_order(
    X: np.ndarray, labels: List[str], scan: List[int]
) -> Tuple[List[int], List[Dict[str, str]]]:
    """:func:`independent_columns` in exactly this order, intercept or not."""
    k = X.shape[1]
    length = np.sqrt(np.einsum("ij,ij->j", X, X))
    n = X.shape[0]
    # Fast path. With unit-length columns in scan order, the diagonal of R
    # in an unpivoted QR is what is left of each column after projecting on
    # the ones before it, as long as none of those is dependent. So a
    # diagonal that stays above the tolerance certifies full rank in one
    # LAPACK call; only a deficient design pays for the column-by-column
    # scan that says which column goes and why.
    if n >= k:
        if n >= 8 * k and _full_rank_by_gram(X, scan):
            return sorted(scan), []
        unit = np.where(length > 0, length, 1.0)
        r = np.linalg.qr(X[:, scan] / unit[scan], mode="r")
        if np.all(length[scan] > 0) and np.abs(np.diag(r)).min() >= _TOL:
            return sorted(scan), []
        # Deficient design. X = QR with orthonormal Q, so the columns of R
        # have the lengths and angles of the columns of X: the scan below
        # reaches the same verdicts on the k x k factor as on the n x k
        # design, at k^3 instead of n k^2 (minutes on a wide design with
        # many rows).
        work = np.zeros((r.shape[0], k))  # type: ignore[attr-defined]
        work[:, scan] = r
        X = work
        n = X.shape[0]
        length = np.where(length > 0, np.sqrt(np.einsum("ij,ij->j", X, X)), 0.0)
    basis = np.empty((n, min(n, k)))
    m = 0
    kept: List[int] = []
    omitted: List[Dict[str, str]] = []
    for j in scan:
        if not length[j] > 0:
            omitted.append({"variable": labels[j], "reason": "zero column"})
            continue
        v = X[:, j] / length[j]
        for _ in range(2):  # twice: one Gram-Schmidt pass loses digits
            v = v - basis[:, :m] @ (basis[:, :m].T @ v)
        norm = float(np.sqrt(v @ v))
        if norm < _TOL or m == basis.shape[1]:
            omitted.append(
                {"variable": labels[j], "reason": _dependence(X, labels, kept, j)}
            )
            continue
        basis[:, m] = v / norm
        m += 1
        kept.append(j)
    return sorted(kept), omitted


def _full_rank_by_gram(X: np.ndarray, scan: Sequence[int]) -> bool:
    """Whether the cross-product alone certifies full column rank.

    The Cholesky pivots of the unit-length cross-product are the squared
    diagonal of the QR factor below, known to about ``k * eps``. A smallest
    one of 1e-6 (a residual share of 1e-3, a million times ``_TOL``) leaves
    no doubt; anything smaller is decided by the QR factor, which sees
    dependence down to ``_TOL``. The answer is the same either way, at one
    BLAS product instead of a factorisation of the ``n x k`` design.
    """
    from ._projection import _certified_cholesky

    with np.errstate(all="ignore"):
        gram = X.T @ X
    return _certified_cholesky(gram[np.ix_(scan, scan)]) is not None


def _dependence(X: np.ndarray, labels: List[str], kept: List[int], j: int) -> str:
    """Which kept columns reproduce column ``j``."""
    if not kept:
        return "collinear"
    coef = scaled_lstsq(X[:, kept], X[:, j])
    scale = np.sqrt(np.einsum("ij,ij->j", X[:, kept], X[:, kept])) * np.abs(coef)
    involved = [labels[c] for c, s in zip(kept, scale) if s > 1e-7 * scale.max()]
    if len(involved) == 1:
        return f"collinear with '{involved[0]}'"
    shown = involved[:6] + (["..."] if len(involved) > 6 else [])
    return "linear combination of '" + "', '".join(shown) + "'"


def warn_omitted(who: str, omitted: List[Dict[str, str]], stacklevel: int = 3) -> None:
    """The one note every estimator gives for the regressors it omits."""
    warnings.warn(
        f"{who}: "
        + "; ".join(
            f"note: {o['variable']} omitted because of collinearity ({o['reason']})"
            for o in omitted
        )
        + ". The remaining coefficients are identified; the omitted one is not.",
        UserWarning,
        stacklevel=stacklevel,
    )


def scaled_lstsq(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares on columns of unit length, in the units of ``X``.

    ``np.linalg.lstsq`` drops singular values by their size next to the
    largest one, so without the scaling a regressor in very small units is
    taken for a dependent one and gets a coefficient near zero.
    """
    size = np.linalg.norm(X, axis=0)
    size[size == 0] = 1.0
    out: np.ndarray = _lstsq(X / size, y, rcond=None)[0] / size
    return out


def scaled_qr(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(Q, G)`` with orthonormal ``Q = X G``, for a design of full rank.

    Least squares is ``G @ (Q.T @ y)`` and ``(X'X)^-1`` is ``G @ G.T``. A
    design can be close to collinear and still pass :func:`independent_columns`
    (powers of a calendar year). Its cross-product then has a condition number
    beyond double precision, and the normal equations return noise without
    an error. The factor of the unit-length columns loses only the square root
    of that.
    """
    size = np.linalg.norm(X, axis=0)
    q, r = np.linalg.qr(X / size)
    back: np.ndarray = np.linalg.solve(r, np.eye(r.shape[0])) / size[:, None]
    return q, back


#: 1e-16 over the smallest share of a column that the others leave is what the
#: normal equations lose; below this share a fit changes coordinates
CLOSE = 1e-9


def uncorrelated_basis(
    X: np.ndarray,
    weights: Optional[np.ndarray] = None,
    gram: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Upper triangular ``G`` with uncorrelated columns of unit size in ``X G``.

    None when the columns of ``X`` are not close to collinear (the smallest
    eigenvalue of their unit-diagonal cross-product is above :data:`CLOSE`) or
    when one is an exact combination of others. Centre ``X`` before, when the
    model has a constant. Any triangular ``G`` leaves the fit as it is, so what
    its own rounding does is harmless as long as ``X G`` is computed from the
    original columns. ``gram`` is the (weighted) cross-product, when the
    caller has it.
    """
    n, k = X.shape
    if k < 2 or n <= k:
        return None
    if gram is None:
        gram = X.T @ (X if weights is None else X * weights[:, None])
    norm = np.sqrt(np.diag(gram))
    if not (np.all(np.isfinite(gram)) and np.all(norm > 0)):
        return None
    if not np.linalg.eigvalsh(gram / norm[:, None] / norm)[0] <= CLOSE:
        return None
    D = X if weights is None else X * np.sqrt(weights)[:, None]
    try:
        G = np.triu(scaled_qr(D)[1])
    except np.linalg.LinAlgError:
        return None
    # the share of its length that each column adds to those before it
    if not np.all(np.abs(np.diag(G)) * norm < 1.0 / _TOL):
        return None  # a copy, up to rounding
    total = float(n) if weights is None else float(weights.sum())
    G = np.asarray(G * np.sqrt(total), dtype=float)
    return G if np.all(np.isfinite(G)) else None


def largest_columns(
    X: np.ndarray, names: Sequence[str], intercept: bool = True
) -> Tuple[List[int], List[Dict[str, str]]]:
    """:func:`independent_columns` with the choice of Stata's ``regress``.

    The rule for what is dependent is the same (``_TOL``): one exact
    dependence takes one column out, and a column that is only close to
    collinear stays, whatever else is in the design. Which member of a
    dependent set goes follows ``regress``: the column with the most
    variation left is taken first, again and again, so the one with the least
    variation of its own goes and not the one written last. Used for the
    commands whose Stata original runs ``regress`` on the design.
    ``intercept=False``: the sums of squares are taken around zero.

    Columns with the same variation left (the two halves of a pair of
    complementary dummies) differ in Stata by rounding error. Here the first
    one written is kept. Stata 18 does so in 277 of 300 random pairs
    ``dm``, ``1 - dm``; with three or more dummies its choice has no pattern.
    """
    X = np.asarray(X, dtype=float)
    labels = [str(v) for v in names]
    keep, omitted = independent_columns(X, labels)
    if not omitted:
        return keep, omitted
    return _scan_in_order(X, labels, _by_size(X, labels, intercept))


def _by_size(X: np.ndarray, labels: List[str], intercept: bool) -> List[int]:
    """Column order of ``regress``: the constant, then the most variation left."""
    k = X.shape[1]
    flat = (np.ptp(X, axis=0) == 0) & (X[0] != 0)
    order: List[int] = []
    Z = X
    if intercept and flat.any():
        named = [j for j in np.flatnonzero(flat) if labels[j] in _INTERCEPTS]
        order = [int(named[0] if named else np.flatnonzero(flat)[0])]
        Z = X - X.mean(axis=0)
        Z[:, flat] = 0.0
    noise = _TOL * np.sqrt(np.einsum("ij,ij->j", X, X))
    left: np.ndarray = np.linalg.qr(Z, mode="r")  # type: ignore[assignment]
    rest = [j for j in range(k) if j not in order]
    while rest:
        size = np.sqrt(np.einsum("ij,ij->j", left, left))
        live = [j for j in rest if size[j] > noise[j]]
        if not live:
            break
        top = max(size[j] for j in live)
        j = next(c for c in live if size[c] >= top * (1.0 - 1e-10))
        q = left[:, j] / size[j]
        for _ in range(2):
            left = left - np.outer(q, q @ left)
        order.append(j)
        rest.remove(j)
    return order + rest


def drop_collinear(
    X: np.ndarray,
    names: Sequence[str],
    who: str,
    formula: Optional[str] = None,
    design_info: Any = None,
    stacklevel: int = 3,
    order: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, List[str], List[Dict[str, str]], List[int]]:
    """Remove dependent columns from a design and announce it.

    Returns the reduced design, its column names, the omission records
    (empty when the design has full rank) and the positions kept. With a
    formula and its patsy design, columns are scanned in the order the
    formula writes them, so ``y ~ a + b + c`` with ``a + b + c = 1`` omits
    ``c``, as Stata would. ``order`` gives the scan order directly, for
    a design that holds more than the formula's columns (fixed-effect
    indicators appended after them).
    """
    X = np.asarray(X, dtype=float)
    labels = [str(n) for n in names]
    if X.ndim != 2 or X.shape[1] < 2:
        return X, labels, [], list(range(X.shape[1] if X.ndim == 2 else 0))
    if order is not None:
        order = [int(j) for j in order]
    elif formula and design_info is not None:
        from ..regression.ols import _written_column_order

        order = _written_column_order(formula, design_info, X.shape[1])
    keep, omitted = independent_columns(X, labels, order)
    if not omitted:
        return X, labels, [], keep
    warn_omitted(who, omitted, stacklevel=stacklevel + 1)
    return X[:, keep], [labels[j] for j in keep], omitted, keep


def drop_collinear_names(
    frame: Any,
    x: Sequence[str],
    who: str,
    stacklevel: int = 3,
    constant: bool = True,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """The regressors of ``x`` that are independent given a constant.

    For the estimators that take a list of columns and add the constant
    themselves. ``frame`` holds the estimation rows. ``constant=False``
    is a model without one (``y ~ x - 1``).
    """
    cols = [str(v) for v in x]
    if not cols:
        return cols, []
    lead = ["_cons"] if constant else []
    design = np.column_stack(
        [np.ones(len(frame)) for _ in lead]
        + [np.asarray(frame[v], dtype=float) for v in cols]
    )
    _, kept, omitted, _ = drop_collinear(
        design, lead + cols, who, stacklevel=stacklevel + 1
    )
    return [v for v in kept if v != "_cons"], omitted


def stata_omissions(
    X: np.ndarray,
    names: Sequence[str],
    weights: Optional[np.ndarray] = None,
    intercept: bool = True,
) -> List[Tuple[int, str]]:
    """The columns Stata's ``regress`` omits: ``(position, reason)`` pairs.

    The rule was read off Stata 18 runs (``_generate_stata_collinear.do``):
    with ``S`` the cross-product of the columns in deviations from their
    means (raw without an intercept), take the column with the largest sum
    of squares left, sweep it out, and repeat. A column is omitted once
    less than 1e-9 of its own sum of squares is left. Written order plays
    no part, so the choice depends on the units of the columns. Columns
    with the same amount left (the last two of a full set of dummies) are
    separated in Stata by rounding error; here the earlier one is omitted,
    which is what Stata does in the judge example of the Mixtape (``t1`` of
    ``t1`` ... ``t6``, ``judge_pre_2``). With ``intercept=False`` no column is
    taken for the constant and the sums of squares are around zero, as in
    ``regress, noconstant``.
    """
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    labels = [str(v) for v in names]
    w = np.ones(X.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    flat = (np.ptp(X, axis=0) == 0) & (X[0] != 0)
    const = next((j for j in np.flatnonzero(flat) if labels[j] in _INTERCEPTS), None)
    if not intercept:
        const = None
    elif const is None and flat.any():
        const = int(np.flatnonzero(flat)[0])
    Z = X if const is None else X - (w @ X) / w.sum()
    left = (Z * w[:, None]).T @ Z
    if const is not None:
        left[flat, :] = left[:, flat] = 0.0
    total = np.diag(left).copy()
    rest = np.ones(k, dtype=bool)
    if const is not None:
        rest[const] = False
    while rest.any():
        ss = np.where(rest & (np.diag(left) > _STATA_TOL * total), np.diag(left), 0.0)
        top = float(ss.max())
        if top <= 0:
            break
        j = int(np.flatnonzero(ss >= top * (1.0 - 1e-10))[-1])
        rest[j] = False
        left -= np.outer(left[:, j], left[j, :] / left[j, j])
    share = np.clip(np.diag(left), 0.0, None) / np.where(total > 0, total, 1.0)
    return [
        (
            int(j),
            (
                f"{share[j]:.1e} of its variation is left given the columns kept"
                if total[j] > 0
                else "no variation"
            ),
        )
        for j in np.flatnonzero(rest)
    ]


__all__ = [
    "drop_collinear",
    "drop_collinear_names",
    "independent_columns",
    "largest_columns",
    "scaled_lstsq",
    "scaled_qr",
    "stata_omissions",
    "warn_omitted",
]
