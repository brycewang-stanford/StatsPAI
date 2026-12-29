"""Singular value decomposition with a second algorithm behind numpy's."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np


def svd(
    a: Any, full_matrices: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``numpy.linalg.svd``, tried again with QR iteration when it gives up.

    LAPACK's divide and conquer (``gesdd``) now and then stops with "SVD did
    not converge" on a finite matrix of deficient rank, on some processors and
    not on others. A bootstrap of a factor model decomposes thousands of such
    matrices, since a unit drawn twice is a row repeated. ``gesvd`` is slower
    and does not have the problem. What numpy can decompose is returned as
    numpy gives it; a matrix with missing or infinite entries still fails.
    """
    try:
        u, s, vt = np.linalg.svd(a, full_matrices=full_matrices)
    except np.linalg.LinAlgError:
        A = np.asarray(a, dtype=float)
        if A.ndim != 2 or not np.all(np.isfinite(A)):
            raise
        from scipy import linalg

        u, s, vt = linalg.svd(A, full_matrices=full_matrices, lapack_driver="gesvd")
    return u, s, vt
