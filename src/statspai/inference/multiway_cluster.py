"""
General N-way cluster-robust variance estimator (Cameron-Gelbach-Miller 2011).

Extends the two-way clustering idea to N dimensions using the inclusion-
exclusion formula:

    V_{1..M} = Σ_{S ⊆ {1,..,M}, S≠∅} (-1)^{|S|+1} V_{∩_{m∈S} G_m}

where ``V_{·}`` is the standard Liang-Zeger one-way cluster sandwich using
the intersection grouping. The resulting matrix is projected onto the
PSD cone by zeroing negative eigenvalues.

Also exposes:

- :func:`multiway_cluster_vcov`: raw V computation from (X, resid, clusters).
- :func:`cluster_robust_se`: thin wrapper returning SE only.
- :func:`cr3_jackknife_vcov`: CR3 cluster-jackknife variance (delete-one-
  cluster) -- more conservative than CR1 and often preferred for
  few-cluster designs (Bell-McCaffrey 2002, Niccodemi et al. 2020).

References
----------
Cameron, A.C., Gelbach, J.B., Miller, D.L. (2011). "Robust Inference with
Multiway Clustering." JBES, 29(2), 238-249. [@cameron2011robust]

Bell, R.M., McCaffrey, D.F. (2002). "Bias reduction in standard errors
for linear regression with multi-stage samples." Survey Methodology.

MacKinnon, J.G., Nielsen, M.Ø., Webb, M.D. (2022). "Cluster-robust
inference: A guide to empirical practice." Journal of Econometrics. [@mackinnon2023cluster]
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._projection import recentre

# ======================================================================
# Internals
# ======================================================================


def _factorize(arr: Any) -> Tuple[np.ndarray, int]:
    codes, uniq = pd.factorize(arr, sort=False, use_na_sentinel=True)
    if (codes < 0).any():
        raise ValueError("NaN in cluster variable.")
    return codes.astype(np.int64), len(uniq)


def _intersection_codes(
    cluster_list: List[np.ndarray], idx_subset: Sequence[int]
) -> np.ndarray:
    """Build integer codes for the intersection cluster of the selected
    dimensions: one code per unique combination of the dimensions' levels.

    Each dimension is factorized to dense integer codes, then the per-row
    code tuples are relabelled via ``np.unique(..., axis=0)``. This is
    collision-free for any cluster dtype.

    Correctness fix (v1.17.0): the previous implementation joined the
    dimensions into a single string with a ``"\\0"`` separator, but NumPy
    fixed-width unicode strips the embedded NUL, so e.g. ``(1, 23)`` and
    ``(12, 3)`` both collapsed to ``"123"``. That undercounted the
    intersection clusters and biased the multiway-cluster VCOV (it no longer
    matched the canonical ``sandwich::vcovCL`` / ``sp.twoway_cluster``
    two-way result). See MIGRATION.md and tests/r_parity module 56.
    """
    if len(idx_subset) == 1:
        codes, _ = _factorize(cluster_list[idx_subset[0]])
        return codes
    cols = [_factorize(cluster_list[i])[0] for i in idx_subset]
    stacked = np.column_stack(cols)
    _, inv = np.unique(stacked, axis=0, return_inverse=True)
    return np.asarray(inv, dtype=np.int64).ravel()


def _one_way_sandwich(
    X: np.ndarray,
    resid: np.ndarray,
    codes: np.ndarray,
    XtX_inv: np.ndarray,
    df_adjust: bool = True,
    n_params: Optional[int] = None,
) -> np.ndarray:
    """Liang-Zeger sandwich with small-sample correction (CR1).

    Delegates to the canonical ``core._vcov.sandwich_vcov`` (CLAUDE.md §4):
    the CR1 correction is its ``'cr1'`` factor (G/max(G-1,1) * (n-1)/max(n-p,1)).
    Verified byte-identical to the prior hand-rolled sandwich for G >= 2.
    """
    from ..core._vcov import sandwich_vcov

    p = n_params if n_params is not None else X.shape[1]
    scores = X * resid[:, None]
    return sandwich_vcov(
        XtX_inv,
        scores,
        clusters=codes,
        correction="cr1" if df_adjust else "none",
        n_params=p,
    )


def _project_psd(V: np.ndarray) -> np.ndarray:
    """Zero negative eigenvalues of a symmetric matrix.

    A coefficient left without a variance gets NaN (``psd_adjust``).
    """
    from .jackknife import psd_adjust

    V_sym = 0.5 * (V + V.T)
    fixed, n_negative = psd_adjust(V_sym)
    if n_negative:
        return np.asarray(fixed)
    # rounding only
    eigvals, eigvecs = np.linalg.eigh(V_sym)
    if (eigvals < 0).any():
        eigvals = np.maximum(eigvals, 0.0)
        V_sym = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return np.asarray(V_sym)


def _project_psd_reghdfe(V: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
    """:func:`_project_psd` in the units ``reghdfe`` uses.

    Setting negative eigenvalues to zero depends on the units of the
    regressors. ``reghdfe`` divides each one by its standard deviation (over
    the sample, without weights, before the fixed effects are swept out) and
    repairs the variance of those coefficients, so the units of the data do
    not matter.
    """
    from .jackknife import psd_adjust

    sd = X_raw.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    fixed, n_negative = psd_adjust(V * np.outer(sd, sd))
    return np.asarray(fixed / np.outer(sd, sd)) if n_negative else _project_psd(V)


def _project_psd_with_cons(
    V_centred: np.ndarray, means: np.ndarray, sd: Optional[np.ndarray] = None
) -> np.ndarray:
    """Repair with ``_cons`` in the matrix; returns the block of the slopes.

    ``V_centred`` is the variance of the coefficients on ``[X, 1]`` with ``X``
    centred, the constant last. The constant of the original regressors is
    ``c - means'b``. Stata's ``areg`` and ``xtreg, fe`` repair the variance of
    ``(b, _cons)`` in the units of the data (``sd=None``); ``ppmlhdfe`` that of
    ``(b * sd, _cons)``.
    """
    from .jackknife import psd_adjust

    k = len(means)
    T = np.eye(k + 1)
    T[k, :k] = -np.asarray(means, dtype=float)
    unit = np.ones(k + 1)
    if sd is not None:
        unit[:k] = np.where(sd > 0, sd, 1.0)
    fixed, n_negative = psd_adjust(T @ V_centred @ T.T * np.outer(unit, unit))
    if not n_negative:
        return _project_psd(V_centred[:k, :k])
    return np.asarray((fixed / np.outer(unit, unit))[:k, :k])


def _warn_if_lost(who: str, V: np.ndarray) -> None:
    """Warn when :func:`_project_psd` left a coefficient without a variance."""
    lost = int(np.isnan(np.diag(V)).sum())
    if lost:
        from ._psd import warn_multiway

        warn_multiway(who, lost, V, stacklevel=4)


# ======================================================================
# Public API
# ======================================================================


def multiway_cluster_vcov(
    X: np.ndarray,
    resid: np.ndarray,
    clusters: Union[np.ndarray, List[np.ndarray]],
    df_adjust: bool = True,
    n_params: Optional[int] = None,
    psd_correct: bool = True,
) -> np.ndarray:
    """Compute N-way cluster-robust variance of an OLS coefficient vector.

    Parameters
    ----------
    X : ndarray, shape (n, k)
        Design matrix used in the regression.
    resid : ndarray, shape (n,)
        OLS residuals.
    clusters : ndarray or list of ndarrays
        One or more cluster variables, one per dimension. Non-numeric
        labels are supported.
    df_adjust : bool, default True
        If True, apply the G/(G-1) * (n-1)/(n-k) CR1 finite-sample
        correction per component variance. If False, uses raw sandwich
        (useful when the caller has already degreed-freedom adjusted).
    n_params : int, optional
        Override for the ``k`` used in DOF adjustment; useful when FEs
        have been absorbed (pass total absorbed DOF here).
    psd_correct : bool, default True
        Project V onto PSD cone by zeroing negative eigenvalues. When the
        only coefficient has a negative variance nothing is left of it: the
        entry is NaN and a ``RuntimeWarning`` says so. The repair works on
        the matrix as it is, so its result depends on the units of ``X``
        when an eigenvalue is negative, as in Stata and R.

    Returns
    -------
    ndarray, shape (k, k)
        Multiway-cluster-robust variance-covariance matrix.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 200
    >>> firm = rng.integers(0, 10, size=n)
    >>> year = rng.integers(0, 8, size=n)
    >>> X = np.column_stack([np.ones(n), rng.normal(size=n)])
    >>> resid = rng.normal(size=n)
    >>> V = sp.multiway_cluster_vcov(X, resid, [firm, year])
    >>> V.shape
    (2, 2)
    """
    X = np.asarray(X, dtype=np.float64)
    resid = np.asarray(resid, dtype=np.float64).ravel()
    if not isinstance(clusters, list):
        clusters = [clusters]
    cluster_list = [np.asarray(c) for c in clusters]
    n, k = X.shape
    if n != resid.size:
        raise ValueError("X and resid length mismatch.")
    if any(c.size != n for c in cluster_list):
        raise ValueError("Cluster length mismatch.")

    X, basis = recentre(X)
    XtX = X.T @ X
    XtX_inv = np.linalg.inv(XtX)

    M = len(cluster_list)
    V = np.zeros((k, k))
    for r in range(1, M + 1):
        for combo in combinations(range(M), r):
            codes = _intersection_codes(cluster_list, combo)
            sign = (-1) ** (r + 1)
            V += sign * _one_way_sandwich(
                X,
                resid,
                codes,
                XtX_inv,
                df_adjust=df_adjust,
                n_params=n_params,
            )
    if basis is not None:
        V = basis @ V @ basis.T

    if psd_correct:
        V = _project_psd(V)
        _warn_if_lost("multiway_cluster_vcov", V)
    return V


def cluster_robust_se(
    X: np.ndarray,
    resid: np.ndarray,
    clusters: Union[np.ndarray, List[np.ndarray]],
    **kwargs: Any,
) -> np.ndarray:
    """Return cluster-robust standard errors (diagonal sqrt of vcov).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 200
    >>> firm = rng.integers(0, 10, size=n)
    >>> year = rng.integers(0, 8, size=n)
    >>> X = np.column_stack([np.ones(n), rng.normal(size=n)])
    >>> resid = rng.normal(size=n)
    >>> se = sp.cluster_robust_se(X, resid, [firm, year])
    >>> se.round(3).tolist()
    [0.061, 0.011]
    """
    V = multiway_cluster_vcov(X, resid, clusters, **kwargs)
    return np.asarray(np.sqrt(np.maximum(np.diag(V), 0.0)))


# ======================================================================
# CR3 cluster jackknife
# ======================================================================


def cr3_jackknife_vcov(
    X: np.ndarray,
    y: np.ndarray,
    cluster: np.ndarray,
) -> np.ndarray:
    """CR3 cluster-jackknife variance (delete-one-cluster).

    Drops each cluster in turn, refits OLS on the reduced sample, and
    forms the empirical variance of the leave-one-out coefficient vector.
    Scales by (G-1)/G. Often more conservative than CR1/CR2 and useful
    when clusters are unbalanced (Bell-McCaffrey 2002).

    Complexity is O(G · k²) refits; suitable when G <= a few hundred.

    Parameters
    ----------
    X : ndarray, shape (n, k)
    y : ndarray, shape (n,)
    cluster : ndarray, shape (n,)

    Returns
    -------
    ndarray, shape (k, k)

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 200
    >>> firm = rng.integers(0, 10, size=n)
    >>> X = np.column_stack([np.ones(n), rng.normal(size=n)])
    >>> y = X @ np.array([1.0, 0.5]) + rng.normal(size=n)
    >>> V = sp.cr3_jackknife_vcov(X, y, firm)
    >>> V.shape
    (2, 2)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    codes, G = _factorize(cluster)
    n, k = X.shape

    # Full-sample coefs
    coef_full = _lstsq(X, y, rcond=None)[0]

    coefs = np.empty((G, k))
    for g in range(G):
        mask = codes != g
        Xg = X[mask]
        yg = y[mask]
        coefs[g] = _lstsq(Xg, yg, rcond=None)[0]

    diff = coefs - coef_full
    V = (G - 1) / G * (diff.T @ diff)
    return _project_psd(V)


__all__ = [
    "multiway_cluster_vcov",
    "cluster_robust_se",
    "cr3_jackknife_vcov",
]
