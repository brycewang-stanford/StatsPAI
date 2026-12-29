"""``lstsq``, ``pinv`` and ``matrix_rank`` that do not depend on units.

``numpy.linalg`` decides what is rank deficient by the size of a singular
value next to the largest one. That is a statement about the units of the
data as much as about dependence. With total assets in yuan (1e12) or a Unix
timestamp among the controls, the constant is below the cut-off once there
are a few hundred rows; numpy then drops it without a word, and the
coefficients of the other regressors are those of another model.

The functions here take the place of the calls without a tolerance of their
own:

* a matrix that numpy finds of full rank and well conditioned gets numpy's
  answer, bit for bit;
* otherwise the columns are brought to unit length and the question is asked
  again. Only when the scaled matrix has a higher rank, that is when numpy
  took a difference in units for dependence, is the scaled solution returned;
* a matrix that is deficient in any units keeps numpy's minimum-norm answer,
  unless its fitted values are wrong.

A column that is nothing but rounding error (a regressor swept out by the
fixed effects) must not be revived by the scaling: see :func:`_noise`.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

#: smallest over largest singular value above which numpy's answer is
#: returned as it is
_WELL = 1e-7
#: the same for a cross-product, whose singular values are squares
_WELL_GRAM = 1e-10
#: cut-off for the eigenvalues of a cross-product scaled to a unit diagonal
_GRAM_TOL = 1e-12


def _noise(length: np.ndarray, n: int) -> bool:
    """Whether some column may be the rounding error of a column swept out.

    Such a column is tiny in absolute terms and next to the others. A constant
    or a ratio beside a column in the billions is small in the second sense
    only.
    """
    if not np.all(np.isfinite(length)) or not np.all(length > 0):
        return True
    rms = length / np.sqrt(max(n, 1))
    return bool(np.any((rms < 1e-6) & (rms < 1e-9 * np.median(rms))))


def lstsq(a: Any, b: Any, rcond: None = None) -> Tuple[Any, Any, int, np.ndarray]:
    """``numpy.linalg.lstsq(a, b, rcond=None)``, free of the units of ``a``."""
    out = np.linalg.lstsq(a, b, rcond=None)
    rank, s = int(out[2]), out[3]
    A = np.asarray(a)
    n, k = A.shape
    if n < k or k == 0 or (rank == k and s[-1] > _WELL * s[0]):
        return out  # type: ignore[return-value]
    A = A.astype(float, copy=False)
    length = np.sqrt(np.einsum("ij,ij->j", A, A))
    if _noise(length, n):
        return out  # type: ignore[return-value]
    coef, resid, scaled_rank, s_scaled = np.linalg.lstsq(A / length, b, rcond=None)
    coef = coef / (length[:, None] if np.ndim(coef) == 2 else length)
    if scaled_rank < k and scaled_rank <= rank:
        # dependent in any units: numpy's choice among the solutions, unless
        # the units cost it the fit itself
        gap = np.max(np.abs(A @ (coef - out[0])), initial=0.0)
        if not gap > 1e-8 * np.max(np.abs(b), initial=0.0):
            return out  # type: ignore[return-value]
    return coef, resid, int(scaled_rank), s_scaled


def matrix_rank(M: Any) -> Any:
    """``numpy.linalg.matrix_rank(M)``, free of the units of the columns."""
    A = np.asarray(M)
    if A.ndim > 2:  # a stack of matrices, one rank each, as numpy does
        flat = A.reshape((-1,) + A.shape[-2:])
        return np.array([matrix_rank(m) for m in flat], int).reshape(A.shape[:-2])
    rank = int(np.linalg.matrix_rank(M))
    if A.ndim != 2 or A.shape[0] < A.shape[1] or rank == A.shape[1]:
        return rank
    A = A.astype(float, copy=False)
    length = np.sqrt(np.einsum("ij,ij->j", A, A))
    if _noise(length, A.shape[0]):
        return rank
    return max(rank, int(np.linalg.matrix_rank(A / length)))


def pinv(a: Any, hermitian: bool = False) -> np.ndarray:
    """``numpy.linalg.pinv(a)``, free of the units of ``a``.

    A symmetric matrix with a diagonal of one sign (a cross-product, a
    covariance, an information matrix or a Hessian at a maximum) is scaled on
    both sides, any other matrix with at least as many rows as columns by
    column. A stack of matrices gives the stack of their inverses.
    """
    A = np.asarray(a, dtype=float)
    out = np.array(np.linalg.pinv(A, hermitian=hermitian))
    n, k = A.shape[-2:]
    if A.ndim > 2:
        # a stack of matrices: only the ill-conditioned ones are looked at again
        if n >= k >= 2 and np.all(np.isfinite(A)):
            s = np.linalg.svd(A, compute_uv=False)
            for at in zip(*np.nonzero(~(s[..., -1] > _WELL * s[..., 0]))):
                out[at] = pinv(A[at], hermitian=hermitian)
        return out
    if n < k or k < 2 or not np.all(np.isfinite(A)):
        return out
    s = np.linalg.svd(A, compute_uv=False)
    scaled = _scaled_symmetric(A, s) if n == k else None
    if scaled is not None:
        return scaled
    if n == k or s[-1] > _WELL * s[0]:
        return out
    rank = int(np.sum(s > 1e-15 * s[0]))
    length = np.sqrt(np.einsum("ij,ij->j", A, A))
    if _noise(length, n):
        return out
    unit = A / length
    if int(np.linalg.matrix_rank(unit)) <= rank < k:
        return out
    return np.asarray(np.linalg.pinv(unit) / length[:, None])


def _scaled_symmetric(A: np.ndarray, s: np.ndarray) -> Optional[np.ndarray]:
    """The scaled inverse of a semi-definite matrix, if numpy misjudged it."""
    k = A.shape[0]
    if s[-1] > _WELL_GRAM * s[0]:
        return None
    d = np.diag(A)
    sign = 1.0 if d[0] > 0 else -1.0
    d = np.sqrt(np.maximum(sign * d, 0.0))
    if _noise(d, 1):
        return None
    R = sign * A / np.outer(d, d)
    if not np.allclose(R, R.T, rtol=0, atol=1e-8):
        return None
    w, Q = np.linalg.eigh((R + R.T) / 2)
    if w[0] < -_GRAM_TOL * w[-1]:
        return None  # indefinite: not one of the matrices meant here
    keep = w > _GRAM_TOL * w[-1]
    if keep.sum() < k and keep.sum() <= int(np.sum(s > 1e-15 * s[0])):
        return None
    half = Q[:, keep] / np.sqrt(w[keep])
    return np.asarray(sign * (half @ half.T) / np.outer(d, d))
