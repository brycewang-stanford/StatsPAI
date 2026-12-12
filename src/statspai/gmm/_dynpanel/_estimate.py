"""GMM solving primitives for dynamic panel models.

The estimator minimises ``(Δy - Wβ)' Z A Z' (Δy - Wβ)`` for a weight matrix
``A``.  Two choices of ``A`` matter:

* **one-step**: ``A₁ = (Σ_i Z_i' H Z_i)^{-1}``, where ``H`` encodes the MA(1)
  structure the first difference induces in i.i.d. errors.  This is the
  efficient weight *under homoskedasticity* and is what Stata's ``xtabond``
  reports by default.
* **two-step**: ``A₂ = (Σ_i Z_i' ê₁ ê₁' Z_i)^{-1}`` from the one-step
  residuals — efficient under arbitrary heteroskedasticity, at the cost of
  a finite-sample bias in the SEs that the Windmeijer (2005) correction
  addresses (see ``_inference``).
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ._moments import Design, first_difference_H, system_H

__all__ = [
    "safe_inv",
    "pinv_ginv",
    "psd_rank",
    "group_index",
    "group_moments",
    "unit_H_blocks",
    "onestep_weight",
    "moment_covariance",
    "gmm_solve",
    "level_sigma2",
]


def _sweep_pivots(M: np.ndarray, tol: Optional[float] = None) -> np.ndarray:
    """Sorted indices of the pivots kept by pivoted sweeping of a PSD matrix.

    A column whose diagonal has been swept down to rounding, relative to its
    own starting value, is collinear with the ones already taken.
    """
    n = M.shape[0]
    if tol is None:
        tol = 1e3 * n * np.finfo(float).eps
    R = np.array(M, dtype=float)
    scale = np.abs(np.diag(R)).copy()
    left = np.ones(n, dtype=bool)
    keep: List[int] = []
    while left.any():
        candidates = np.flatnonzero(left)
        j = int(candidates[np.argmax(R[candidates, candidates])])
        left[j] = False
        if not R[j, j] > tol * scale[j]:
            # the largest one is at rounding level, so the rest are too
            break
        keep.append(j)
        R -= np.outer(R[:, j], R[j, :]) / R[j, j]
    return np.sort(np.array(keep, dtype=int))


def psd_rank(M: np.ndarray) -> int:
    """Rank of a cross-product matrix, whatever the scale of its columns.

    The matrix is scaled to a unit diagonal first: instruments can differ by
    many orders of magnitude, and a rank read off the raw singular values
    would count a small-valued instrument as redundant.
    """
    d = np.sqrt(np.clip(np.diag(M), 0.0, None))
    live = d > 0
    if not live.any():
        return 0
    C = np.asarray(M, dtype=float)[np.ix_(live, live)] / np.outer(d[live], d[live])
    return int(_sweep_pivots(C).size)


def sweep_ginv(M: np.ndarray, tol: Optional[float] = None) -> np.ndarray:
    """Generalized inverse of a symmetric PSD matrix by pivoted sweeping.

    Pivots are taken on the largest remaining diagonal element. A row and
    column whose diagonal has been swept down to rounding is collinear with
    the ones already taken and is set to zero, so the result is the inverse
    of the retained block and zero elsewhere. For a moment covariance this
    amounts to dropping the redundant moments. It is the generalized
    inverse Mata's ``invsym`` returns, which is what makes a two-step fit
    with a singular weight comparable with ``xtdpd`` and ``xtabond2``; the
    Moore-Penrose inverse is another valid choice and gives another
    estimate.
    """
    n = M.shape[0]
    idx = _sweep_pivots(M, tol)
    out = np.zeros((n, n))
    if idx.size:
        out[np.ix_(idx, idx)] = np.linalg.inv(np.asarray(M)[np.ix_(idx, idx)])
    return out


def pinv_ginv(M: np.ndarray) -> np.ndarray:
    """Moore-Penrose inverse of a symmetric PSD matrix.

    Singular values below ``sqrt(eps)`` times the largest one count as zero,
    the tolerance R's ``MASS::ginv`` uses. This is the generalized inverse
    that makes a two-step fit with a singular weight comparable with
    ``plm::pgmm``; :func:`sweep_ginv` is the one ``xtabond2`` uses.
    """
    rtol = float(np.sqrt(np.finfo(float).eps))
    return np.asarray(np.linalg.pinv(np.asarray(M, dtype=float), rcond=rtol))


def safe_inv(
    M: np.ndarray, what: str, stacklevel: int = 3, ginv: str = "invsym"
) -> np.ndarray:
    """Inverse that warns loudly instead of quietly returning garbage.

    Falls back to a generalized inverse (:func:`sweep_ginv` for
    ``ginv='invsym'``, :func:`pinv_ginv` for ``ginv='pinv'``) so the
    computation can finish, but emits a warning naming the matrix — a
    singular weight matrix almost always means collinear regressors or an
    over-saturated instrument set, and both are user-actionable.
    """
    # ``inv`` raises only on an exactly singular pivot. A matrix that is
    # singular to rounding goes through and comes back as noise of order
    # 1e15, so the rank is checked first.
    try:
        if M.size and np.linalg.matrix_rank(M, hermitian=True) < M.shape[0]:
            raise np.linalg.LinAlgError("rank-deficient")
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        warnings.warn(
            f"{what} is singular (rank-deficient); falling back to a "
            f"generalized inverse. Results may be unreliable — check for "
            f"collinear regressors or an over-saturated instrument set.",
            stacklevel=stacklevel,
        )
        return pinv_ginv(M) if ginv == "pinv" else sweep_ginv(M)


def unit_H_blocks(design: Design) -> List[np.ndarray]:
    """The a-priori error covariance ``H`` for each unit's stacked rows.

    Factored out of :func:`onestep_weight` so that the difference-in-Hansen
    machinery can re-form the one-step weight over an instrument *subset*
    without rebuilding the design.
    """
    system = design.has_level_equation
    operator = design.transform_operator
    blocks = []
    for rows in design.unit_rows:
        periods = design.row_period[rows]
        eqs = design.row_eq[rows]
        if design.h == 1:
            blocks.append(np.eye(rows.size))
        elif operator is not None:
            blocks.append(_transform_H(operator, periods, eqs, h=design.h))
        elif system:
            blocks.append(system_H(periods, eqs, h=design.h))
        else:
            blocks.append(first_difference_H(periods))
    return blocks


def onestep_weight(design: Design) -> np.ndarray:
    """``A₁ = (Σ_i Z_i' H_i Z_i)^{-1}``.

    ``H`` is the MA(1) first-difference structure for a pure Arellano-Bond
    fit, and the stacked ``[[MM', M], [M', I]]`` block of Roodman's
    ``h(3)`` once a level equation is present.  Both are gap-aware: the
    off-diagonal links are keyed on the actual period distance, so an
    interior gap breaks them instead of pretending non-adjacent rows share
    an error term.
    """
    m = design.n_instruments
    fast = _banded_ZHZ(design)
    if fast is not None:
        return safe_inv(fast, "GMM weight matrix Z'HZ")
    ZHZ = np.zeros((m, m))
    for rows, H in zip(design.unit_rows, unit_H_blocks(design)):
        Zi = design.Z[rows]
        ZHZ += Zi.T @ H @ Zi
    return safe_inv(ZHZ, "GMM weight matrix Z'HZ")


def _banded_ZHZ(design: Design):
    """``Σ_i Z_i' H_i Z_i`` without a per-unit loop, when ``H`` is banded.

    Under the first-difference transform every non-zero of ``H`` is either a
    diagonal entry or a pair of rows in the same unit at a fixed period
    offset, so the whole sum is a handful of dense products over row
    *pairs* — no unit loop, no per-unit temporary. Forward orthogonal
    deviations have a dense cross-quadrant instead and fall back to the
    explicit blocks; that path is the rarer one and stays exact either way.
    """
    if design.h == 1:
        return design.Z.T @ design.Z
    if design.transform_operator is not None:
        return None
    Z = design.Z
    unit = design.row_unit
    period = design.row_period
    is_diff = design.row_eq == 0

    diag = np.where(is_diff, 2.0, 1.0)
    ZHZ = Z.T @ (Z * diag[:, None])
    span = int(period.max()) + 2

    def _pair_term(mask_a, mask_b, offset, weight):
        """Rows (a, b) in the same unit with ``period_b == period_a + offset``."""
        idx_a = np.flatnonzero(mask_a)
        idx_b = np.flatnonzero(mask_b)
        if idx_a.size == 0 or idx_b.size == 0:
            return
        # Row keys are unique per (unit, period, equation), so a sorted
        # lookup finds each partner in one pass.
        keys_b = unit[idx_b] * span + period[idx_b]
        order = np.argsort(keys_b, kind="stable")
        keys_sorted = keys_b[order]
        want = unit[idx_a] * span + period[idx_a] + offset
        pos = np.clip(np.searchsorted(keys_sorted, want), 0, keys_sorted.size - 1)
        hit = keys_sorted[pos] == want
        if not hit.any():
            return
        block = Z[idx_a[hit]].T @ Z[idx_b[order][pos[hit]]]
        ZHZ[...] += weight * (block + block.T)

    _pair_term(is_diff, is_diff, 1, -1.0)
    if design.has_level_equation and design.h == 3:
        _pair_term(is_diff, ~is_diff, 0, 1.0)
        _pair_term(is_diff, ~is_diff, -1, -1.0)
    return ZHZ


def _transform_H(
    M: np.ndarray, periods: np.ndarray, eqs: np.ndarray, h: int = 3
) -> np.ndarray:
    """``H = [[M M', M], [M', I]]`` from a balanced-grid transform operator.

    ``M`` maps the balanced level grid onto the transformed rows, its row
    ``a`` being stored period ``a + 1``.  Restricting it to the rows and
    level periods a unit actually has gives that unit's ``H`` — the
    "all blocks the same" convention ``xtabond2`` documents.  Deriving
    ``H`` from ``M`` rather than hard-coding a band keeps every transform
    on one definition.
    """
    is_diff = eqs == 0
    n = periods.size
    H = np.zeros((n, n))
    d_idx = np.flatnonzero(is_diff)
    l_idx = np.flatnonzero(~is_diff)
    rows = periods[d_idx] - 1
    if d_idx.size:
        Md = M[rows]
        H[np.ix_(d_idx, d_idx)] = Md @ Md.T
    if l_idx.size:
        H[np.ix_(l_idx, l_idx)] = np.eye(l_idx.size)
        if d_idx.size and h == 3:
            cross = M[np.ix_(rows, periods[l_idx])]
            H[np.ix_(d_idx, l_idx)] = cross
            H[np.ix_(l_idx, d_idx)] = cross.T
    return H


def group_index(groups: Sequence[np.ndarray], n_rows: int):
    """``(order, starts)`` for a segment sum over ``groups``."""
    groups = list(groups)
    codes = np.empty(n_rows, dtype=np.int64)
    for j, rows in enumerate(groups):
        codes[rows] = j
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(groups)))
    return order, starts


def group_moments(
    Z: np.ndarray,
    resid: np.ndarray,
    groups: Sequence[np.ndarray],
    index=None,
) -> np.ndarray:
    """``(n_groups, m)`` matrix of ``Z_g' ê_g``.

    One segment sum rather than a Python loop over groups; every clustered
    accumulation in this package is a product of two of these.
    """
    order, starts = group_index(groups, Z.shape[0]) if index is None else index
    return np.add.reduceat((Z * resid[:, None])[order], starts, axis=0)


def moment_covariance(
    Z: np.ndarray,
    resid: np.ndarray,
    unit_rows: Sequence[np.ndarray],
    index=None,
) -> np.ndarray:
    """``Ω = Σ_g Z_g' ê_g ê_g' Z_g`` — the clustered moment "meat".

    Written as ``G'G`` over the per-group moment vectors: the same
    arithmetic as an outer-product loop, handed to BLAS instead.
    """
    G = group_moments(Z, resid, unit_rows, index=index)
    return np.asarray(G.T @ G)


def gmm_solve(
    W: np.ndarray, Z: np.ndarray, dy: np.ndarray, weight: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form linear GMM.

    Returns ``(beta, Minv, WZ)`` where ``Minv = (W'Z A Z'W)^{-1}`` doubles
    as the conventional (efficient-weight) variance factor.
    """
    WZ = W.T @ Z
    M = WZ @ weight @ WZ.T
    Minv = safe_inv(M, "moment matrix W'ZAZ'W")
    beta = Minv @ (WZ @ weight @ (Z.T @ dy))
    return beta, Minv, WZ


def level_sigma2(resid: np.ndarray, design: Design, k: int) -> float:
    """σ̂² of the idiosyncratic error, from the **transformed** rows only.

    A first-differenced error has variance ``2σ²`` under i.i.d. levels, so
    Stata's ``xtabond`` reports ``σ̂² = ê*'ê* / (2 (N* − k))`` where ``N*``
    counts transformed rows.  Level-equation residuals still contain the
    fixed effect ``α_i`` and therefore carry no information about ``σ²``;
    ``xtabond2`` excludes them for the same reason (it uses the same
    transformed-only sum, with ``2 N*`` rather than ``2 (N* − k)`` in the
    denominator — a finite-sample convention, so its Sargan statistic sits a
    factor ``N*/(N* − k)`` above the ``xtabond`` one).

    The 2 is the diagonal of the a-priori covariance ``H`` the one-step
    weight assumes, and σ̂² has to be on the same scale as ``H``. Forward
    orthogonal deviations are orthonormal (``M M' = I``) and ``h=1`` takes
    ``H = I``; in both cases the factor is 1, ``σ̂² = ê*'ê* / (N* − k)``.
    (Until 1.40 the factor 2 was applied there too, which halved σ̂²:
    classical one-step standard errors were too small by about ``√2`` and
    the Sargan statistic doubled, against xtabond2's ``orthogonal`` and
    ``h(1)``.)

    This is the scale used by the classical one-step VCE and by the Sargan
    statistic.
    """
    rows = design.row_eq == 0
    r = resid[rows]
    n_star = int(rows.sum())
    unit_diagonal = design.transform_operator is not None or design.h == 1
    factor = 1.0 if unit_diagonal else 2.0
    return float(r @ r) / (factor * max(n_star - k, 1))
