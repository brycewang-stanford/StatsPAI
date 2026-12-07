"""Data with exactly the given means, standard deviations and correlations.

:func:`corr2data` is Stata's ``corr2data``: it draws normal variables and
transforms them so that the *sample* moments equal the requested ones, not
just their expectations. Draw ``Z`` (``n x k``, standard normal), centre
its columns, whiten them so that ``Z'Z / (n - 1)`` is the identity, then
multiply by a square root of the target covariance and add the means.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["corr2data"]

_ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]


def _square_root(matrix: np.ndarray, what: str) -> np.ndarray:
    """``L`` with ``L L' = matrix`` for a positive semi-definite matrix."""
    vals, vecs = np.linalg.eigh(matrix)
    top = max(float(vals.max()), 0.0)
    if vals.min() < -1e-10 * max(top, 1.0):
        raise MethodIncompatibility(
            f"sp.corr2data: the {what} matrix is not positive semi-definite "
            f"(smallest eigenvalue {vals.min():.3g}); no data have it.",
            recovery_hint="Check the off-diagonal entries: the matrix must "
            "be a possible correlation (covariance) matrix.",
        )
    root: np.ndarray = vecs * np.sqrt(np.clip(vals, 0.0, None))
    return root


def _vector(value: Any, k: int, what: str) -> np.ndarray:
    v = np.asarray(value, dtype=float).ravel()
    if v.size == 1:
        v = np.full(k, float(v[0]))
    if v.size != k or not np.all(np.isfinite(v)):
        raise MethodIncompatibility(
            f"sp.corr2data: {what} needs {k} finite numbers, got {v.size}.",
            recovery_hint=f"Pass one {what[:-1]} per variable.",
        )
    return v


def corr2data(
    n: int,
    corr: Optional[Union[np.ndarray, pd.DataFrame, Sequence[Sequence[float]]]] = None,
    *,
    means: Optional[_ArrayLike] = None,
    sds: Optional[_ArrayLike] = None,
    cov: Optional[Union[np.ndarray, pd.DataFrame, Sequence[Sequence[float]]]] = None,
    names: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Draw ``n`` rows whose sample moments are exactly the ones given.

    Stata's ``corr2data``. The sample means are ``means``, the sample
    standard deviations (divisor ``n - 1``, as Stata's ``summarize``) are
    ``sds`` and the sample correlations are ``corr``, to rounding. The
    variables are linear transformations of normal draws, but with exact
    moments they are not a random sample from a normal distribution: use
    them to build examples with known moments, not for simulation studies
    of sampling variability.

    Parameters
    ----------
    n : int
        Number of rows; more than the number of variables.
    corr : array-like or DataFrame, optional
        Correlation matrix (symmetric, unit diagonal, positive
        semi-definite). Default: the identity. A DataFrame supplies the
        variable names.
    means : array-like or float, optional
        Sample means; default 0.
    sds : array-like or float, optional
        Sample standard deviations; default 1. Not with ``cov``.
    cov : array-like or DataFrame, optional
        Covariance matrix instead of ``corr`` and ``sds`` (Stata's
        ``cov()``).
    names : list of str, optional
        Column names; default ``x1``, ``x2``, ...
    seed : int, optional
        Seed of the normal draws.

    Returns
    -------
    pandas.DataFrame
        ``n`` rows, one column per variable.

    Raises
    ------
    MethodIncompatibility
        When the matrix is not a valid correlation (covariance) matrix, or
        the options conflict.
    DataInsufficient
        When ``n`` is not larger than the number of variables.

    Notes
    -----
    A singular (positive semi-definite) matrix is accepted: the variables
    then satisfy its exact linear restrictions.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> R = np.array([[1.0, 0.5], [0.5, 1.0]])
    >>> df = sp.corr2data(50, R, means=[10, 0], sds=[2, 1], names=["y", "x"], seed=1)
    >>> round(float(df["y"].mean()), 10), round(float(df["y"].std()), 10)
    (10.0, 2.0)
    >>> round(float(df.corr().loc["y", "x"]), 10)
    0.5
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise MethodIncompatibility(
            f"sp.corr2data: n must be an integer, got {n!r}.",
            recovery_hint="Pass the number of rows, e.g. n=1000.",
        )
    if corr is not None and cov is not None:
        raise MethodIncompatibility(
            "sp.corr2data: pass corr= or cov=, not both.",
            recovery_hint="cov= already fixes the standard deviations.",
        )
    if cov is not None and sds is not None:
        raise MethodIncompatibility(
            "sp.corr2data: sds= cannot be combined with cov=; the "
            "covariance matrix holds the variances.",
            recovery_hint="Drop sds=, or pass corr= with sds=.",
        )
    given = cov if cov is not None else corr
    frame_names = list(given.columns) if isinstance(given, pd.DataFrame) else None
    if given is None:
        k = (
            len(names)
            if names is not None
            else (len(np.atleast_1d(means)) if means is not None else 1)
        )
        matrix = np.eye(k)
    else:
        matrix = np.asarray(given, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise MethodIncompatibility(
                f"sp.corr2data: the matrix must be square, got shape "
                f"{matrix.shape}.",
                recovery_hint="Pass a k x k correlation or covariance matrix.",
            )
        k = matrix.shape[0]
    if not np.all(np.isfinite(matrix)) or not np.allclose(
        matrix, matrix.T, rtol=0.0, atol=1e-12 * max(1.0, np.abs(matrix).max())
    ):
        raise MethodIncompatibility(
            "sp.corr2data: the matrix must be finite and symmetric.",
            recovery_hint="Check the entries above and below the diagonal.",
        )
    matrix = (matrix + matrix.T) / 2.0
    if cov is None:
        if not np.allclose(np.diag(matrix), 1.0, rtol=0.0, atol=1e-12):
            raise MethodIncompatibility(
                "sp.corr2data: a correlation matrix has ones on the diagonal.",
                recovery_hint="Pass a covariance matrix as cov=.",
            )
        sd = np.ones(k) if sds is None else _vector(sds, k, "sds")
        if np.any(sd < 0):
            raise MethodIncompatibility(
                "sp.corr2data: standard deviations cannot be negative.",
                recovery_hint="Check sds=.",
            )
        target = matrix * np.outer(sd, sd)
        what = "correlation"
    else:
        if np.any(np.diag(matrix) < 0):
            raise MethodIncompatibility(
                "sp.corr2data: a covariance matrix has non-negative variances "
                "on the diagonal.",
                recovery_hint="Check the diagonal of cov=.",
            )
        target = matrix
        what = "covariance"
    mu = np.zeros(k) if means is None else _vector(means, k, "means")
    if names is not None:
        cols = [str(c) for c in names]
    elif frame_names is not None:
        cols = [str(c) for c in frame_names]
    else:
        cols = [f"x{j + 1}" for j in range(k)]
    if len(cols) != k or len(set(cols)) != k:
        raise MethodIncompatibility(
            f"sp.corr2data: {k} variables need {k} distinct names, got {cols}.",
            recovery_hint="Pass one name per variable.",
        )
    if int(n) <= k:
        raise DataInsufficient(
            f"sp.corr2data: {n} rows cannot have exact moments for {k} "
            "variables; n must exceed the number of variables.",
            recovery_hint=f"Use n > {k}.",
        )
    root = _square_root(target, what)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((int(n), k))
    z -= z.mean(axis=0)
    # whiten: sample covariance (divisor n - 1) exactly the identity
    chol = np.linalg.cholesky(z.T @ z / (int(n) - 1))
    z = np.linalg.solve(chol, z.T).T
    values = z @ root.T + mu
    return pd.DataFrame(values, columns=cols)
