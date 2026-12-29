"""
Numba-accelerated computational kernels for StatsPAI.

Provides JIT-compiled hot-path routines for OLS estimation, sandwich
covariance matrices, and clustered standard errors.  When Numba is not
installed the module exposes pure-NumPy fallbacks so the rest of the
package never breaks.

Usage inside StatsPAI
---------------------
>>> from statspai.core._numba_kernels import ols_fit, sandwich_hc, cluster_meat
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import numpy as np

from ._linalg import lstsq as _lstsq
from ._projection import _LARGE, weighted_gram

_DecoratedFn = TypeVar("_DecoratedFn", bound=Callable[..., Any])

# --------------------------------------------------------------------------- #
#  Numba availability detection
# --------------------------------------------------------------------------- #

try:
    from numba import njit, prange  # type: ignore[import-untyped]

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    # Transparent no-op decorator so the pure-Python definitions below
    # compile without any change in call signature.
    def njit(
        *args: Any,
        **kwargs: Any,
    ) -> Callable[[_DecoratedFn], _DecoratedFn] | _DecoratedFn:
        """Identity decorator when numba is absent."""

        def _wrap(fn: _DecoratedFn) -> _DecoratedFn:
            return fn

        if args and callable(args[0]):
            return cast(_DecoratedFn, args[0])
        return _wrap

    def prange(*args: Any, **kwargs: Any) -> range:
        """Mimic ``numba.prange`` as a plain ``range``."""
        return range(*args, **kwargs)


_NUMBA_CACHE = HAS_NUMBA and Path(__file__).exists()


# --------------------------------------------------------------------------- #
#  Optional Rust backend: ``statspai_hdfe.cluster_meat`` sums the meat over
#  fixed blocks of sorted clusters (the same result at any thread count).
#  ``cluster_meat`` below no longer sorts and so no longer calls it; the
#  sorted-block kernels stay for callers that already hold sorted data.
# --------------------------------------------------------------------------- #
from .._rust_backend import rust as _rust_hdfe  # noqa: E402

_HAS_RUST_CLUSTER = _rust_hdfe is not None


# --------------------------------------------------------------------------- #
#  Core OLS kernel
# --------------------------------------------------------------------------- #
# NOTE: the explicit-loop ``_xtx`` / ``_xty`` normal-equation helpers were
# removed when ``ols_fit`` moved to a QR solve (squaring cond(X) via X'X was
# the root cause of the NIST StRD Filippelli/Wampler accuracy loss). The
# sandwich kernels below build their own X'-weighted-X meat directly.


def ols_fit(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast OLS via QR factorisation: ``X = QR``, ``beta = R^{-1} Q' y``.

    Solving the normal equations ``(X'X) beta = X'y`` directly squares the
    condition number of ``X`` and loses roughly half the available digits on
    ill-conditioned designs (polynomial regression, near-collinear covariates).
    The thin QR route never forms ``X'X``, so the achieved accuracy tracks
    ``cond(X)`` rather than ``cond(X)**2``.  On the NIST StRD certification
    suite this lifts the worst case (Filippelli, a degree-10 polynomial fit)
    from 0 correct digits to ~7, while leaving well-conditioned fits unchanged
    to ~1e-12.  See ``tests/numerical_accuracy/test_nist_strd_ols.py``.

    Returns
    -------
    params : ndarray (k,)
    fitted : ndarray (n,)
    residuals : ndarray (n,)
    """
    try:
        Q, R = np.linalg.qr(X)
        params = np.linalg.solve(R, Q.T @ y)
    except np.linalg.LinAlgError:
        # Rank-deficient design: fall back to the SVD minimum-norm solution.
        params = _lstsq(X, y, rcond=None)[0]
    fitted = X @ params
    residuals = y - fitted
    return params, fitted, residuals


# --------------------------------------------------------------------------- #
#  Sandwich (HC) covariance helpers
# --------------------------------------------------------------------------- #


@njit(cache=_NUMBA_CACHE)
def _sandwich_meat_hc0(X: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Meat of HC0 sandwich: X' diag(e^2) X."""
    n, k = X.shape
    out = np.zeros((k, k))
    for i in range(n):
        e2 = residuals[i] * residuals[i]
        for j in range(k):
            xj = X[i, j] * e2
            for m in range(j, k):
                out[j, m] += xj * X[i, m]
    for j in range(k):
        for m in range(j + 1, k):
            out[m, j] = out[j, m]
    return out


def sandwich_hc(
    X: np.ndarray,
    residuals: np.ndarray,
    XtX_inv: np.ndarray,
    hc_type: str = "hc1",
) -> np.ndarray:
    """
    Heteroskedasticity-robust covariance matrix (HC0–HC3).

    Parameters
    ----------
    X : (n, k) array
    residuals : (n,) array
    XtX_inv : (k, k) array – precomputed (X'X)^{-1}
    hc_type : str
        One of 'hc0', 'hc1', 'hc2', 'hc3'.

    Returns
    -------
    (k, k) covariance matrix
    """
    n, k = X.shape
    hc_type = hc_type.lower()

    if hc_type in ("hc0", "hc1"):
        if n * k * k >= _LARGE:
            # one BLAS product per block of rows: ten times the compiled
            # triple loop on a design with sixty columns
            meat = weighted_gram(X, residuals**2)
        else:
            meat = _sandwich_meat_hc0(X, residuals)
        if hc_type == "hc1":
            meat = meat * (n / (n - k))
    elif hc_type in ("hc2", "hc3"):
        h = np.sum(X * (X @ XtX_inv), axis=1)  # diagonal of hat matrix
        if hc_type == "hc2":
            w = residuals**2 / (1 - h)
        else:
            w = residuals**2 / (1 - h) ** 2
        if n * k * k >= _LARGE and bool(np.all(w >= 0)):
            meat = weighted_gram(X, w)
        else:
            meat = (X * w[:, None]).T @ X
    else:
        raise ValueError(f"Unknown hc_type: {hc_type}")

    return cast(np.ndarray, XtX_inv @ meat @ XtX_inv)


# --------------------------------------------------------------------------- #
#  Clustered standard errors (fast path)
# --------------------------------------------------------------------------- #


@njit(cache=_NUMBA_CACHE)
def _cluster_meat_sorted(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_starts: np.ndarray,
    cluster_ends: np.ndarray,
) -> np.ndarray:
    """
    Compute cluster-robust meat matrix when data is pre-sorted by cluster.

    Parameters
    ----------
    cluster_starts, cluster_ends : 1-d int arrays of length G
        cluster_starts[g] is the first row of cluster g;
        cluster_ends[g] is one-past-the-last row.
    """
    k = X.shape[1]
    G = cluster_starts.shape[0]
    meat = np.zeros((k, k))
    score_g = np.zeros(k)

    for g in range(G):
        # zero out
        for j in range(k):
            score_g[j] = 0.0
        for i in range(cluster_starts[g], cluster_ends[g]):
            for j in range(k):
                score_g[j] += X[i, j] * residuals[i]
        for j in range(k):
            for m in range(j, k):
                meat[j, m] += score_g[j] * score_g[m]
    # symmetrise
    for j in range(k):
        for m in range(j + 1, k):
            meat[m, j] = meat[j, m]
    return meat


def cluster_meat(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_ids: np.ndarray,
) -> np.ndarray:
    """
    Cluster-robust meat matrix ``sum_g s_g s_g'``, ``s_g = sum_{i in g} u_i x_i``.

    One pass over the rows: the labels are factorised (hashing, O(n)) and
    the cluster scores summed with one ``bincount`` per column, which adds
    the rows of each cluster in row order, so the result does not depend
    on the thread count or on how the rows are sorted. This replaced a
    stable sort of the rows by cluster followed by the sorted-block kernel
    (Rust or numba): on two million rows and five columns 0.03 s against
    0.29 s, the sort and the row gather dominating.

    Parameters
    ----------
    X : (n, k)
    residuals : (n,)
    cluster_ids : (n,) integer or object cluster labels

    Returns
    -------
    meat : (k, k) array
    """
    import pandas as pd

    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    r = np.asarray(residuals, dtype=np.float64).ravel()
    codes, levels = pd.factorize(np.asarray(cluster_ids), sort=False)
    G = len(levels)
    k = X.shape[1]
    scores = np.empty((G, k))
    for j in range(k):
        scores[:, j] = np.bincount(codes, weights=r * X[:, j], minlength=G)
    return np.asarray(scores.T @ scores)


# --------------------------------------------------------------------------- #
#  HAC (Newey-West) kernel — vectorised NumPy, no Numba needed
# --------------------------------------------------------------------------- #


def hac_meat(
    X: np.ndarray,
    residuals: np.ndarray,
    max_lags: int | None = None,
) -> np.ndarray:
    """
    Newey-West HAC meat matrix with Bartlett kernel.

    Parameters
    ----------
    X : (n, k)
    residuals : (n,)
    max_lags : int or None
        If None, uses floor(4*(n/100)^{2/9}).

    Returns
    -------
    (k, k) meat matrix
    """
    n = X.shape[0]
    if max_lags is None:
        max_lags = int(np.floor(4 * (n / 100) ** (2 / 9)))

    # The Newey-West HAC meat is the unnormalised autocovariance sum
    # S = sum_t m_t m_t' + sum_{j=1..L} w_j * (sum_t m_t m_{t-j}'
    # + sum_t m_{t-j} m_t'), so the sandwich V = (X'X)^{-1} S (X'X)^{-1}
    # is on the same scale as OLS/HC. The pre-fix kernel divided Gamma_j
    # by n, which made V too small by a factor of n and SE too small by
    # sqrt(n) — on n = 200 the parity test against R sandwich::NeweyWest
    # and Stata `newey` showed sp HAC SE ~14x smaller than the textbook
    # answer (parity finding #13, 2026-05-28). Same family of bug as
    # the sp.qreg Powell sandwich (finding #8).
    moments = X * residuals[:, None]
    gamma0 = moments.T @ moments
    total = gamma0.copy()

    for j in range(1, max_lags + 1):
        gamma_j = moments[j:].T @ moments[:-j]
        w = 1 - j / (max_lags + 1)
        total += w * (gamma_j + gamma_j.T)

    return cast(np.ndarray, total)
