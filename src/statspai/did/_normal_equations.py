"""Normal equations of a first stage with several fixed effects.

Unit effects next to state x year effects are collinear by construction: in
every state the unit dummies and the state-year dummies add up to the same
column. A sparse LU of such a matrix need not stop. A pivot that is zero in
exact arithmetic comes out as 1e-16, the "solution" carries a null-space part
of size 1e16, and the numbers computed from it look like any other. The rank
is therefore read off the pivots, not off an error message.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

from .._deferred import sparse, splu
from ..core._linalg import lstsq as _lstsq

if TYPE_CHECKING:
    from scipy.sparse.linalg import SuperLU

__all__ = ["identified_rows", "less_level_means", "solve_normal_equations"]

#: A pivot of the scaled matrix is one minus the R-squared of its column on the
#: columns before it. A slope on the calendar year beside a unit effect, two
#: years observed, has 6e-8.
_PIVOT_TOL = 1e-10
_RIDGE = 1e-13


def less_level_means(
    x: np.ndarray, codes: Optional[np.ndarray], untreated: np.ndarray
) -> np.ndarray:
    """Covariates less their untreated mean at each level of a fixed effect.

    The fixed effect (or the intercept, with ``codes=None``) spans what is
    taken off, so neither the fit nor the slopes change. Left in, a covariate
    such as a population of 1e8 that moves by 1e3 within the unit is one with
    the unit effects to ten digits, and the pivots cannot tell it from a
    collinear one. A covariate that is constant within the levels becomes a
    column of zeros, not of rounding errors.
    """
    at = np.zeros(len(x), dtype=int) if codes is None else np.asarray(codes, dtype=int)
    n_levels = int(at.max(initial=0)) + 1
    count = np.bincount(at[untreated], minlength=n_levels)
    out = np.array(x, dtype=float)
    for j in range(out.shape[1]):
        # twice: the second pass takes off what rounding left of the first
        for _ in range(2):
            total = np.bincount(
                at[untreated], weights=out[untreated, j], minlength=n_levels
            )
            out[:, j] -= (total / np.maximum(count, 1))[at]
        noise = 1e-13 * float(np.abs(x[:, j]).max(initial=0.0))
        for rows in (np.ones(len(x), dtype=bool), untreated):
            if not float(np.abs(out[rows, j]).max(initial=0.0)) > noise:
                out[rows, j] = 0.0
    return out


def _independent_columns(m: sparse.csc_matrix, n_last: int = 0) -> np.ndarray:
    """A maximal independent set of columns of a unit-diagonal PSD matrix.

    Symmetric elimination, in an order that keeps it sparse. The small ridge
    gives a dependent column a pivot of the size of the ridge, so elimination
    goes on past it and one pass finds them all. The ``n_last`` trailing
    columns (the covariates) come after all others, in their own order: where
    a covariate and the fixed effects are collinear, the covariate goes.
    """
    first = m.shape[0] - n_last
    keep = np.zeros(m.shape[0], dtype=bool)
    if first:
        block = m[:first][:, :first]
        lu = splu(
            (block + _RIDGE * sparse.identity(first, format="csc")).tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        keep[:first] = np.abs(lu.U.diagonal())[lu.perm_c] > _PIVOT_TOL
    if n_last:
        on = np.flatnonzero(keep)
        rest = m[first:][:, first:].toarray()
        if on.size:
            cross = m[on][:, first:].toarray()
            rest = rest - cross.T @ splu(m[on][:, on]).solve(cross)
        for j in range(n_last):
            pivot = rest[j, j]
            if pivot > _PIVOT_TOL:
                keep[first + j] = True
                rest = rest - np.outer(rest[:, j], rest[j]) / pivot
    return keep


def _scaled(gram: sparse.spmatrix) -> Tuple[sparse.csc_matrix, np.ndarray]:
    diagonal = np.asarray(gram.diagonal(), dtype=float)
    scale = np.zeros_like(diagonal)
    seen = diagonal > 0
    scale[seen] = 1.0 / np.sqrt(diagonal[seen])
    d = sparse.diags(scale)
    return (d @ gram @ d).tocsc(), scale


def _full_rank_lu(gram: sparse.csc_matrix) -> Optional[SuperLU]:
    """The LU of ``gram`` when no pivot says that a column is dependent."""
    try:
        lu = splu(gram)
    except RuntimeError:  # exactly singular
        return None
    pivots = np.abs(lu.U.diagonal())[lu.perm_c]
    return lu if bool((pivots > _PIVOT_TOL * gram.diagonal()).all()) else None


def solve_normal_equations(
    gram: sparse.spmatrix, rhs: np.ndarray, *, n_last: int = 0
) -> np.ndarray:
    """Solve ``gram @ x = rhs`` for ``gram = A'A``, of full rank or not.

    With collinear columns the solution that leaves a dependent set at zero is
    returned; every estimable combination of it is the least-squares value.
    The last ``n_last`` columns are covariates: one that is collinear with the
    fixed effects is left out of the model, as fixest does.
    """
    gram = gram.tocsc()
    lu = _full_rank_lu(gram)
    if lu is not None:
        return np.asarray(lu.solve(rhs), dtype=float)

    m, scale = _scaled(gram)
    b = (scale * np.asarray(rhs, dtype=float).T).T
    keep = _independent_columns(m, n_last) & (scale > 0)
    out = np.zeros_like(b)
    lu = splu(m[keep][:, keep])
    out[keep] = lu.solve(b[keep])
    out[keep] += lu.solve((b - m @ out)[keep])
    held = np.ones(len(keep), dtype=bool)
    if n_last:
        held[-n_last:] = keep[-n_last:]
    size = float(np.abs(b).max(initial=0.0))
    if not float(np.abs(m @ out - b)[held].max(initial=0.0)) <= 1e-9 * size:
        # The right-hand side is outside the column space (a prediction the
        # sample does not identify), or the rank decision was a close call.
        out = _lstsq(m.toarray(), b, rcond=None)[0]
    return np.asarray((scale * out.T).T, dtype=float)


def identified_rows(
    design_untreated: sparse.spmatrix,
    rows: sparse.spmatrix,
) -> np.ndarray:
    """Which ``rows`` the untreated design can predict.

    A row is predictable when it is orthogonal to the null space of the
    untreated design. Two random vectors of that null space decide it, which
    costs two solves whatever the number of rows.
    """
    gram = (design_untreated.T @ design_untreated).tocsc()
    m, scale = _scaled(gram)
    unseen = scale == 0
    seen = m[~unseen][:, ~unseen]
    null = np.zeros((m.shape[0], 2))
    rng = np.random.default_rng(0)
    if seen.shape[0] and _full_rank_lu(seen) is None:
        keep = _independent_columns(seen)
        part = np.zeros((len(keep), 2))
        part[~keep] = rng.uniform(0.5, 1.5, (int((~keep).sum()), 2))
        part[keep] = -splu(seen[keep][:, keep]).solve(np.asarray(seen[keep] @ part))
        null[~unseen] = part / max(float(np.abs(part).max()), 1e-300)
    null[unseen] = rng.uniform(0.5, 1.5, (int(unseen.sum()), 2))
    scaled = rows.tocsr() @ sparse.diags(np.where(unseen, 1.0, scale))
    length = np.sqrt(np.asarray(scaled.multiply(scaled).sum(axis=1)).ravel())
    off = np.abs(np.asarray(scaled @ null)).max(axis=1)
    return np.asarray(off <= 1e-6 * length)
