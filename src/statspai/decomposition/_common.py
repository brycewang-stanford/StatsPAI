"""
Shared utilities for decomposition analysis.

Provides weighted OLS, logit, bootstrap helpers, and cluster-robust
variance estimation used across multiple decomposition methods.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._default_change import external_stacklevel
from .._deferred import stats
from .._input_validation import require_choice
from ..core._binned_kde import binned_density_at, silverman_bandwidth
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)


def bootstrap_or_none(inference: str, function: str) -> str:
    """``inference=`` of a method without an analytical variance formula.

    ``"analytical"`` was the default through 1.67 and never gave a standard
    error: it is a deprecated spelling of ``"none"``.
    """
    if isinstance(inference, str) and inference == "analytical":
        warnings.warn(
            f"{function}: inference='analytical' is deprecated. There is no "
            "analytical formula, so it returns no standard errors, as "
            "inference='none' (the default) does; write that instead. Use "
            "inference='bootstrap' for standard errors.",
            DeprecationWarning,
            # the user's line, also through sp.decompose: Python shows a
            # DeprecationWarning only when it points at the script
            stacklevel=external_stacklevel(),
        )
        return "none"
    require_choice(
        inference, ("none", "bootstrap"), argument="inference", function=function
    )
    return inference


# ════════════════════════════════════════════════════════════════════════
# Weighted OLS
# ════════════════════════════════════════════════════════════════════════


def add_constant(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones."""
    n = X.shape[0]
    return np.column_stack([np.ones(n), X])


def wls(
    y: np.ndarray,
    X: np.ndarray,
    w: Optional[np.ndarray] = None,
    robust: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Weighted least squares with optional HC1 robust variance.

    Parameters
    ----------
    y : (n,) array
    X : (n, k) array — must include constant if desired
    w : (n,) array or None — observation weights (default: 1)
    robust : bool — if True, HC1 sandwich; else σ^2 (X'WX)^{-1}

    Returns
    -------
    beta, vcov, resid
    """
    n, k = X.shape
    if w is None:
        w = np.ones(n)
    w = np.asarray(w, dtype=float)
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    # QR for stability
    Q, R = np.linalg.qr(Xw, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ yw)
    resid = y - X @ beta
    XtWX_inv = np.linalg.inv(R.T @ R)

    if robust:
        # HC1: (X'WX)^{-1} X' diag(w * e^2) X (X'WX)^{-1} * n/(n-k)
        e2 = w * resid**2
        meat = (X * e2[:, None]).T @ X
        vcov = XtWX_inv @ meat @ XtWX_inv * (n / max(n - k, 1))
    else:
        sigma2 = float((w * resid**2).sum() / max(n - k, 1))
        vcov = sigma2 * XtWX_inv

    return beta, vcov, resid


def cluster_vcov(
    X: np.ndarray,
    resid: np.ndarray,
    clusters: np.ndarray,
    w: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Cluster-robust variance (CR1)."""
    n, k = X.shape
    if w is None:
        w = np.ones(n)
    Xw = X * np.sqrt(w)[:, None]
    XtX_inv = np.linalg.inv(Xw.T @ Xw)
    g_arr = np.asarray(clusters)
    g_unique = np.unique(g_arr)
    G = len(g_unique)
    meat = np.zeros((k, k))
    for g in g_unique:
        idx = np.where(g_arr == g)[0]
        u_g = (X[idx] * (w[idx] * resid[idx])[:, None]).sum(axis=0)
        meat += np.outer(u_g, u_g)
    factor = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    return cast(np.ndarray, XtX_inv @ meat @ XtX_inv * factor)


# ════════════════════════════════════════════════════════════════════════
# Logit (Newton-Raphson)
# ════════════════════════════════════════════════════════════════════════


def logit_fit(
    y: np.ndarray,
    X: np.ndarray,
    w: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    warn_on_nonconvergence: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Logit MLE via Newton-Raphson / IRLS.

    Parameters
    ----------
    y : (n,) binary {0, 1}
    X : (n, k) design matrix (with constant)
    w : (n,) weights or None
    max_iter : int
    tol : float
    warn_on_nonconvergence : bool
        Emit a RuntimeWarning if the NR loop exits without convergence.

    Returns
    -------
    beta : (k,) estimates
    vcov : (k, k) model-based covariance

    Notes
    -----
    On near-separated data NR can diverge to large β with collapsing
    probabilities. The clip at ±30 keeps η finite; if convergence is
    not achieved within max_iter the caller gets warned and should
    consider ridge-penalised logit or entropy balancing instead.
    """
    n, k = X.shape
    if w is None:
        w = np.ones(n)
    w = np.asarray(w, dtype=float)
    beta = np.zeros(k)
    converged = False
    for _ in range(max_iter):
        eta = X @ beta
        eta = np.clip(eta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        W_diag = w * p * (1 - p)
        grad = X.T @ (w * (y - p))
        H = -(X * W_diag[:, None]).T @ X
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:  # pragma: no cover
            step = _lstsq(H, grad, rcond=None)[0]
        beta_new = beta - step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new
    if not converged and warn_on_nonconvergence:
        warnings.warn(
            f"logit_fit did not converge within {max_iter} iterations "
            "(possible separation or near-separation). Results may be "
            "unreliable; consider reducing dimensionality or trimming "
            "extreme propensity scores.",
            RuntimeWarning,
            stacklevel=2,
        )
    # Covariance
    eta = np.clip(X @ beta, -30, 30)
    p = 1.0 / (1.0 + np.exp(-eta))
    W_diag = w * p * (1 - p)
    info = (X * W_diag[:, None]).T @ X
    try:
        vcov = np.linalg.inv(info)
    except np.linalg.LinAlgError:  # pragma: no cover
        vcov = _pinv(info)
    return beta, vcov


def logit_predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Predicted probabilities from logit coefficients."""
    eta = np.clip(X @ beta, -30, 30)
    return cast(np.ndarray, 1.0 / (1.0 + np.exp(-eta)))


# ════════════════════════════════════════════════════════════════════════
# Bootstrap helpers
# ════════════════════════════════════════════════════════════════════════


def bootstrap_stat(
    stat_fn: Callable[[np.ndarray], Union[float, np.ndarray]],
    n: int,
    n_boot: int = 499,
    rng: Optional[np.random.Generator] = None,
    strata: Optional[np.ndarray] = None,
    clusters: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Generic non-parametric bootstrap.

    Parameters
    ----------
    stat_fn : function(idx: np.ndarray) -> scalar or 1-d array
        Called with resampled row indices.
    n : int — total sample size
    n_boot : int — number of bootstrap replications
    rng : np.random.Generator or None
    strata : (n,) or None — stratum id for stratified bootstrap
    clusters : (n,) or None — cluster id for block bootstrap

    Returns
    -------
    (n_boot, d) array of bootstrap replications (d=1 for scalar stat)
    """
    if rng is None:
        rng = np.random.default_rng(12345)
    results: list[Union[float, np.ndarray]] = []
    n_failed = 0
    for _ in range(n_boot):
        if clusters is not None:
            g_arr = np.asarray(clusters)
            g_unique = np.unique(g_arr)
            g_sample = rng.choice(g_unique, size=len(g_unique), replace=True)
            idx = np.concatenate([np.where(g_arr == g)[0] for g in g_sample])
        elif strata is not None:
            s_arr = np.asarray(strata)
            s_unique = np.unique(s_arr)
            idx_parts = []
            for s in s_unique:
                s_idx = np.where(s_arr == s)[0]
                idx_parts.append(rng.choice(s_idx, size=len(s_idx), replace=True))
            idx = np.concatenate(idx_parts)
        else:
            idx = rng.integers(0, n, size=n)
        try:
            results.append(stat_fn(idx))
        except Exception:  # noqa: BLE001
            n_failed += 1
            continue
    if not results:
        raise ConvergenceFailure("All bootstrap replications failed.")
    # Warn if more than 5% of replications failed silently
    if n_failed > 0.05 * n_boot:
        warnings.warn(
            f"{n_failed}/{n_boot} bootstrap replications failed "
            f"({100 * n_failed / n_boot:.1f}%). "
            "SE estimates are based on the successful subset. Check "
            "for degenerate resamples or numerical issues in stat_fn.",
            RuntimeWarning,
            stacklevel=2,
        )
    arr = np.asarray(results, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def usable_draws(boot: np.ndarray, n_boot: int, function: str) -> Optional[np.ndarray]:
    """The finite replications, or None when ten or fewer are left. It warns
    in both cases: the standard errors use fewer draws, or there are none."""
    finite = np.asarray(boot[np.isfinite(boot).all(axis=1)])
    enough = len(finite) > 10
    if enough and len(finite) == len(boot):
        return finite
    warnings.warn(
        f"{function}: {len(finite)} of {n_boot} bootstrap replications have a "
        "finite result; "
        + (
            "the standard errors use these."
            if enough
            else "standard errors need more than 10 and are not computed "
            "(se is None)."
        ),
        RuntimeWarning,
        stacklevel=3,
    )
    return finite if enough else None


def wild_bootstrap_stat(
    stat_fn: Callable[[np.ndarray], Union[float, np.ndarray]],
    resid: np.ndarray,
    fitted: np.ndarray,
    n_boot: int = 499,
    rng: Optional[np.random.Generator] = None,
    weights: str = "rademacher",
    clusters: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Wild (multiplier) bootstrap for residual-based decomposition statistics.

    Generates pseudo-outcomes ``y* = fitted + v_i * resid_i`` with i.i.d.
    multipliers ``v_i ∈ {-1, 1}`` (Rademacher) or two-point Mammen weights,
    keeping ``X`` fixed. ``stat_fn`` is called with the bootstrap pseudo-y;
    it must accept a 1-d numpy array of length ``n``.

    For cluster-robust wild bootstrap (Cameron-Gelbach-Miller 2008), pass a
    ``clusters`` vector — multipliers then share within cluster.

    Parameters
    ----------
    stat_fn : callable(y_star) -> scalar or 1-d array
    resid : (n,) baseline residuals
    fitted : (n,) baseline fitted values
    n_boot : int
    rng : np.random.Generator or None
    weights : {"rademacher", "mammen"}
    clusters : (n,) cluster id or None

    Returns
    -------
    (n_boot, d) bootstrap replications.
    """
    if rng is None:
        rng = np.random.default_rng(12345)
    resid = np.asarray(resid, dtype=float)
    fitted = np.asarray(fitted, dtype=float)
    n = len(resid)
    out: list[Union[float, np.ndarray]] = []
    n_failed = 0

    if clusters is not None:
        c_arr = np.asarray(clusters)
        c_unique, c_idx = np.unique(c_arr, return_inverse=True)
        n_g = len(c_unique)
    else:
        c_idx = None
        n_g = n

    for _ in range(n_boot):
        if weights == "rademacher":
            v_g = rng.choice([-1.0, 1.0], size=n_g)
        elif weights == "mammen":
            # Mammen (1993) two-point distribution
            phi = (1.0 + np.sqrt(5.0)) / 2.0
            p = phi / np.sqrt(5.0)
            v_g = np.where(rng.random(n_g) < p, -(phi - 1.0), phi)
        else:
            raise MethodIncompatibility(
                f"unknown weights {weights!r}",
                recovery_hint="Use weights='rademacher' or weights='mammen'.",
                diagnostics={"weights": weights},
            )
        v = v_g if c_idx is None else v_g[c_idx]
        y_star = fitted + v * resid
        try:
            out.append(stat_fn(y_star))
        except Exception:  # noqa: BLE001
            n_failed += 1
            continue
    if not out:
        raise ConvergenceFailure("All wild-bootstrap replications failed.")
    if n_failed > 0.05 * n_boot:
        warnings.warn(
            f"{n_failed}/{n_boot} wild-bootstrap replications failed "
            f"({100 * n_failed / n_boot:.1f}%). SE estimates use the "
            "successful subset.",
            RuntimeWarning,
            stacklevel=2,
        )
    arr = np.asarray(out, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def bootstrap_ci(
    boot: np.ndarray,
    point: np.ndarray,
    alpha: float = 0.05,
    method: str = "percentile",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bootstrap CIs and SEs.

    Parameters
    ----------
    boot : (n_boot, d) replications
    point : (d,) point estimate
    alpha : float — two-sided significance
    method : {'percentile', 'basic', 'normal'}

    Returns
    -------
    se : (d,) bootstrap std
    lo : (d,) lower bound
    hi : (d,) upper bound
    """
    boot = np.atleast_2d(boot)
    if boot.shape[1] == 1 and boot.shape[0] > 1 and point.size > 1:
        boot = boot.T
    se = boot.std(axis=0, ddof=1)
    if method == "percentile":
        lo = np.quantile(boot, alpha / 2, axis=0)
        hi = np.quantile(boot, 1 - alpha / 2, axis=0)
    elif method == "basic":
        q_lo = np.quantile(boot, alpha / 2, axis=0)
        q_hi = np.quantile(boot, 1 - alpha / 2, axis=0)
        lo = 2 * point - q_hi
        hi = 2 * point - q_lo
    elif method == "normal":
        z = stats.norm.ppf(1 - alpha / 2)
        lo = point - z * se
        hi = point + z * se
    else:
        raise MethodIncompatibility(
            f"unknown method {method!r}",
            recovery_hint=(
                "Use method='percentile', method='basic', or method='normal'."
            ),
            diagnostics={"method": method},
        )
    return se, lo, hi


# ════════════════════════════════════════════════════════════════════════
# Weighted quantile / density / CDF
# ════════════════════════════════════════════════════════════════════════


def weighted_quantile(
    y: np.ndarray, q: Union[float, np.ndarray], w: Optional[np.ndarray] = None
) -> Union[float, np.ndarray]:
    """
    Weighted quantile via empirical CDF inversion.
    """
    y = np.asarray(y, dtype=float)
    if w is None:
        w = np.ones_like(y)
    w = np.asarray(w, dtype=float)
    order = np.argsort(y)
    y_s = y[order]
    w_s = w[order]
    cum = np.cumsum(w_s) / w_s.sum()
    q_arr = np.atleast_1d(q)
    out = np.interp(q_arr, cum, y_s)
    if np.isscalar(q):
        return float(out[0])
    return cast(np.ndarray, out)


def weighted_quantile_hmisc(
    y: np.ndarray, q: Union[float, np.ndarray], w: Optional[np.ndarray] = None
) -> Union[float, np.ndarray]:
    """Hmisc/dineq-compatible weighted quantile.

    This ports ``Hmisc::wtd.quantile(type="quantile")``. With unit
    weights it is R's default type-7 quantile; with weights it collapses
    duplicate values, uses ``1 + (sum(w) - 1) * p`` as the fractional
    order, and right-continuous constant interpolation on the weighted
    order statistic.
    """
    y = np.asarray(y, dtype=float).ravel()
    if w is None:
        w = np.ones_like(y)
    w = np.asarray(w, dtype=float).ravel()
    if y.shape[0] != w.shape[0]:
        raise MethodIncompatibility(
            "y and w must have the same length",
            recovery_hint="Pass one positive weight per outcome observation.",
            diagnostics={"n_y": y.shape[0], "n_w": w.shape[0]},
        )

    mask = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        raise DataInsufficient("at least one positive finite weight is required")
    y = y[mask]
    w = w[mask]

    if np.any((np.asarray(q) < 0) | (np.asarray(q) > 1)):
        raise MethodIncompatibility(
            "quantile probabilities must be between 0 and 1",
            recovery_hint="Pass quantile probabilities in the closed unit interval.",
            diagnostics={"q": np.asarray(q).tolist()},
        )

    order = np.argsort(y, kind="mergesort")
    y_s = y[order]
    w_s = w[order]
    uniq, inverse = np.unique(y_s, return_inverse=True)
    w_collapsed = np.bincount(inverse, weights=w_s)
    cum = np.cumsum(w_collapsed)
    n = float(w_collapsed.sum())

    q_arr = np.atleast_1d(q).astype(float)
    pos = 1.0 + (n - 1.0) * q_arr
    low = np.maximum(np.floor(pos), 1.0)
    high = np.minimum(low + 1.0, n)
    frac = np.mod(pos, 1.0)

    xout = np.concatenate([low, high])
    idx = np.searchsorted(cum, xout, side="left")
    idx = np.clip(idx, 0, len(uniq) - 1)
    vals = uniq[idx]
    k = len(q_arr)
    # Written so that two equal order statistics give exactly that value: the
    # RIF indicator compares observations with this quantile, and a rounding
    # error of 1e-16 would move the observation at the quantile across it.
    out = vals[:k] + frac * (vals[k:] - vals[:k])
    if np.isscalar(q):
        return float(out[0])
    return cast(np.ndarray, out)


def _bw_nrd0(y: np.ndarray) -> float:
    """Silverman's rule-of-thumb bandwidth (see :mod:`statspai.core._binned_kde`)."""
    return silverman_bandwidth(y)


def kde_at_dineq(y: np.ndarray, point: float, w: Optional[np.ndarray] = None) -> float:
    """Gaussian kernel density of ``y`` at ``point``, as R ``dineq`` uses it.

    The density behind the R packages ``dineq`` (``rif``) and ``rifreg``
    for the quantile RIF: observation masses ``w / sum(w)`` (equal masses
    when ``w`` is ``None``), Silverman's rule-of-thumb bandwidth on the
    observations, and the binned estimator of
    :func:`statspai.core._binned_kde.binned_density_at` with its output
    range collapsed onto ``point``. Observations with non-positive weight
    are dropped before anything is computed. ``dineq`` keeps them in the
    bandwidth (it returns ``NA`` for their RIF); with no such observations
    the two agree to about 1e-15 (black-box check in
    ``tests/reference_parity/test_binned_kde_blackbox.py``).
    """
    y = np.asarray(y, dtype=float).ravel()
    if w is None:
        keep = y
        mass = np.full(y.size, 1.0 / y.size)
    else:
        w = np.asarray(w, dtype=float).ravel()
        positive = w > 0
        keep = y[positive]
        mass = w[positive] / w[positive].sum()
    return binned_density_at(keep, float(point), weights=mass)


def weighted_ecdf(
    y_eval: np.ndarray, y_sample: np.ndarray, w: Optional[np.ndarray] = None
) -> np.ndarray:
    """Weighted ECDF evaluated at y_eval."""
    y_sample = np.asarray(y_sample, dtype=float)
    y_eval = np.atleast_1d(y_eval).astype(float)
    if w is None:
        w = np.ones_like(y_sample)
    w = np.asarray(w, dtype=float)
    order = np.argsort(y_sample)
    ys = y_sample[order]
    ws = w[order]
    cum = np.cumsum(ws) / ws.sum()
    idx = np.searchsorted(ys, y_eval, side="right") - 1
    idx = np.clip(idx, -1, len(ys) - 1)
    out = np.where(idx < 0, 0.0, cum[np.clip(idx, 0, len(ys) - 1)])
    return out


def kde_at(y: np.ndarray, point: float, w: Optional[np.ndarray] = None) -> float:
    """Gaussian kernel density at a single point (weighted)."""
    y = np.asarray(y, dtype=float)
    if w is None:
        w = np.ones_like(y)
    w = np.asarray(w, dtype=float)
    n_eff = (w.sum() ** 2) / (w**2).sum()
    sigma = float(np.sqrt(np.cov(y, aweights=w)))
    if sigma <= 0 or not np.isfinite(sigma):
        y_std = float(y.std())
        sigma = y_std if y_std > 0 else 1.0
    h = 1.06 * float(sigma) * n_eff ** (-0.2)
    h = max(h, 1e-6)
    kern = np.exp(-0.5 * ((y - point) / h) ** 2) / (h * np.sqrt(2 * np.pi))
    return float(np.average(kern, weights=w))


# ════════════════════════════════════════════════════════════════════════
# Significance formatting
# ════════════════════════════════════════════════════════════════════════


def gini_population(y: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    """Plug-in (population) Gini of the weighted empirical distribution.

    The exact area formula ``sum_i L_{i+1} p_i - L_i p_{i+1}`` over the
    piecewise-linear Lorenz curve, as ``dineq::gini.wtd`` and
    ``ineq::Gini(corr = FALSE)``. This is the functional whose RIF
    ``influence_function(y, "gini")`` returns. ``rifreg::compute_gini``
    targets the same area but integrates it with ``integrate()``
    (rel.tol 1.2e-4), so it differs in the fifth significant digit.
    """
    y = np.asarray(y, dtype=float).ravel()
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float).ravel()
    order = np.argsort(y, kind="stable")
    y_s, w_s = y[order], w[order] / w.sum()
    p = np.cumsum(w_s)
    lor = np.cumsum(w_s * y_s)
    if lor[-1] <= 0:
        return float("nan")
    lor = lor / lor[-1]
    return float(np.sum(lor[1:] * p[:-1]) - np.sum(lor[:-1] * p[1:]))


def weighted_gini(y: np.ndarray, w: np.ndarray) -> float:
    """Weighted Gini coefficient (Lerman-Yitzhaki 1989), bias-corrected.

    ``2 cov(y, F) / mu`` with numpy's reliability-weight covariance, i.e.
    the plug-in Gini times ``n / (n - 1)`` for unit weights --
    ``ineq::Gini(corr = TRUE)``. This is ``sp.inequality_index``'s
    documented default. The decomposition machinery uses
    :func:`gini_population` instead, the functional the Gini RIF targets.
    """
    order = np.argsort(y)
    y_s = y[order]
    w_s = w[order]
    W = w_s.sum()
    if W <= 0:
        return float("nan")
    cum_w = np.cumsum(w_s)
    F = (cum_w - 0.5 * w_s) / W
    mu = float(np.average(y_s, weights=w_s))
    if mu <= 0:
        return float("nan")
    return float(2.0 * np.cov(y_s, F, aweights=w_s)[0, 1] / mu)


def statistic_value(
    y: np.ndarray,
    w: np.ndarray,
    stat: str,
    tau: float = 0.5,
    convention: str = "statspai",
) -> float:
    """
    Evaluate a weighted distributional statistic.

    Supported: ``mean``, ``variance``, ``std``, ``quantile`` (with tau),
    ``iqr``, ``gini``, ``log_var``, ``theil_t``, ``theil_l``, ``atkinson``.

    ``convention`` fixes the weighted variance and quantile, which have no
    single definition under non-uniform weights:

    * ``"statspai"`` -- reliability-weight variance
      ``sum w (y - ybar)^2 / (sum w - sum w^2 / sum w)`` and the
      interpolated weighted quantile;
    * ``"hmisc"`` -- ``Hmisc::wtd.var`` (frequency weights,
      ``/ (sum w - 1)``) and ``Hmisc::wtd.quantile``, as
      ``ddecompose::dfl_decompose`` uses.

    With unit weights the two variances coincide.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    if convention not in ("statspai", "hmisc"):
        raise MethodIncompatibility(
            f"convention must be 'statspai' or 'hmisc', got {convention!r}",
            recovery_hint="Use convention='statspai' or convention='hmisc'.",
            diagnostics={"convention": convention},
        )
    hmisc = convention == "hmisc"

    def _var(v: np.ndarray) -> float:
        if hmisc:
            sw = float(w.sum())
            vbar = float(np.sum(w * v) / sw)
            return float(np.sum(w * (v - vbar) ** 2) / (sw - 1.0))
        return float(np.cov(v, aweights=w))

    def _q(t: float) -> float:
        if hmisc:
            return float(weighted_quantile_hmisc(y, t, w=w))
        return float(weighted_quantile(y, t, w=w))

    if stat == "mean":
        return float(np.average(y, weights=w))
    if stat == "variance":
        return _var(y)
    if stat == "std":
        return float(np.sqrt(_var(y)))
    if stat == "quantile":
        return _q(tau)
    if stat == "iqr":
        return _q(0.75) - _q(0.25)
    if stat == "gini":
        # The plug-in Gini, i.e. the mean of its RIF -- so a decomposition's
        # observed gap and its RIF-based components refer to one statistic.
        return gini_population(y, w)
    if stat == "log_var":
        return _var(np.log(np.clip(y, 1e-12, None)))
    if stat == "theil_t":
        yp = np.clip(y, 1e-12, None)
        mu = float(np.average(yp, weights=w))
        if mu <= 0:
            return float("nan")  # pragma: no cover
        return float(np.average((yp / mu) * np.log(yp / mu), weights=w))
    if stat == "theil_l":
        yp = np.clip(y, 1e-12, None)
        mu = float(np.average(yp, weights=w))
        if mu <= 0:
            return float("nan")  # pragma: no cover
        return float(np.log(mu) - np.average(np.log(yp), weights=w))
    if stat == "atkinson":
        yp = np.clip(y, 1e-12, None)
        mu = float(np.average(yp, weights=w))
        if mu <= 0:
            return float("nan")  # pragma: no cover
        return float(1.0 - np.exp(np.average(np.log(yp), weights=w)) / mu)
    raise MethodIncompatibility(
        f"unknown statistic {stat!r}",
        recovery_hint=(
            "Use a supported statistic such as 'mean', 'quantile', 'gini', "
            "'theil_t', 'theil_l', or 'atkinson'."
        ),
        diagnostics={"stat": stat},
    )


def analytical_ci(
    point: Union[float, np.ndarray],
    se: Union[float, np.ndarray],
    alpha: float = 0.05,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """Two-sided normal confidence interval ``point ± z * se``."""
    z = float(stats.norm.ppf(1 - alpha / 2))
    return point - z * se, point + z * se


def sig_stars(pval: float) -> str:
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    if pval < 0.1:
        return "+"
    return ""


# ════════════════════════════════════════════════════════════════════════
# Influence functions (RIF kernel)
# ════════════════════════════════════════════════════════════════════════


def _stata_pctile(y: np.ndarray, p: float, w: np.ndarray) -> float:
    """Stata's ``_pctile``: the first value whose weight share exceeds ``p``.

    When the running share equals ``p`` exactly, the value is averaged with
    the next one ([D] pctile, Methods and formulas).
    """
    order = np.argsort(y, kind="stable")
    ys = y[order]
    cum = np.cumsum(w[order])
    target = p * cum[-1]
    slack = 1e-12 * cum[-1]
    i = int(np.searchsorted(cum, target - slack, side="left"))
    i = min(i, len(ys) - 1)
    if abs(cum[i] - target) <= slack and i + 1 < len(ys):
        return float(0.5 * (ys[i] + ys[i + 1]))
    return float(ys[i])


# Plug-in constant of the Gaussian kernel: 1.3643 times the kernel's
# canonical bandwidth (4 pi)^(-1/10).
_RIFHDREG_BW = 1.3643 * (4.0 * np.pi) ** (-0.1)


def _rif_quantile_rifhdreg(
    y: np.ndarray, tau: float, w: np.ndarray, normal_iqr: float
) -> np.ndarray:
    """Quantile RIF of Stata's ``rifhdreg`` / ``rifvar`` (Rios-Avila).

    ``q`` is Stata's percentile, the indicator is ``y < q``, and the density
    is the Gaussian kernel sum at ``q`` (no grid) with bandwidth
    ``1.3643 (4 pi)^(-1/10) min(sd, IQR / 1.349) n^(-1/5)``. Read off the
    program's output, not its source. With weights, ``n`` is the number of
    rows and the variance divides by ``sum(w) - 1`` for every weight type, so
    the bandwidth depends (slightly) on the scale of the weights, as it does
    in Stata. ``normal_iqr`` is the 1.349: the program uses
    ``2 invnormal(.75)`` for a quantile and the rounded 1.349 for an
    interquantile range.
    """
    total = float(w.sum())
    if total <= 1.0:
        raise MethodIncompatibility(
            "quantile_convention='rifhdreg' needs weights that sum to more than 1",
            recovery_hint=(
                "Rescale the weights so that they average one; Stata's bandwidth "
                "divides the weighted variance by sum(w) - 1."
            ),
            diagnostics={"sum_of_weights": total},
        )
    q = _stata_pctile(y, tau, w)
    mu = float(w @ y) / total
    sd = float(np.sqrt(w @ (y - mu) ** 2 / (total - 1.0)))
    iqr = _stata_pctile(y, 0.75, w) - _stata_pctile(y, 0.25, w)
    spread = min(sd, iqr / normal_iqr) if iqr > 0 else sd
    h = _RIFHDREG_BW * spread * int(np.count_nonzero(w > 0)) ** (-0.2)
    if not h > 0:
        raise DataInsufficient(
            "the outcome has no spread, so its density at the quantile is undefined",
            recovery_hint="Use an outcome that varies.",
        )
    f_q = float(w @ np.exp(-0.5 * ((y - q) / h) ** 2))
    f_q /= total * h * np.sqrt(2.0 * np.pi)
    return cast(np.ndarray, q + (tau - (y < q).astype(float)) / f_q)


# Interquartile range of the standard normal, 2 * invnormal(.75).
_NORMAL_IQR = 1.3489795003921634


def influence_function(
    y: np.ndarray,
    stat: str,
    tau: float = 0.5,
    w: Optional[np.ndarray] = None,
    quantile_convention: str = "statspai",
) -> np.ndarray:
    """
    Per-observation influence function (RIF kernel) of a distributional
    statistic evaluated at the (optionally weighted) empirical distribution
    of ``y``.

    Canonical implementation used by the FFL two-step decomposition
    (``ffl._rif_for_sample``) and — for the overlapping statistics
    ``variance`` and ``gini`` — by ``rif.rif_values``. Supported stats:

        ``quantile`` (with ``tau``), ``mean``, ``variance``, ``std``,
        ``log_var``, ``iqr``, ``gini``, ``theil_t``, ``theil_l``,
        ``atkinson`` (ε = 1).

    When ``w`` is ``None`` the function uses unit weights and thus
    coincides with the classical (unweighted) influence-function formulas.

    Notes
    -----
    For the quantile statistic the density at the quantile is estimated
    via a manual Silverman-of-thumb Gaussian kernel
    (``h = 1.06 · σ · n_eff^{-0.2}``). This matches FFL (2018) and is
    numerically close to — but not identical with —
    ``scipy.stats.gaussian_kde(bw_method='silverman')``; the relative
    bandwidth difference is about 0.5%.
    """
    y = np.asarray(y, dtype=float)
    if w is None:
        w = np.ones_like(y)
    w = np.asarray(w, dtype=float)

    if stat == "quantile":
        if quantile_convention == "statspai":
            q = float(weighted_quantile(y, tau, w=w))
            n_eff = (w.sum() ** 2) / (w**2).sum()
            sigma = np.sqrt(max(float(np.cov(y, aweights=w)), 1e-12))
            h = max(1.06 * sigma * n_eff ** (-0.2), 1e-6)
            kern = np.exp(-0.5 * ((y - q) / h) ** 2) / (h * np.sqrt(2 * np.pi))
            f_q = max(float(np.average(kern, weights=w)), 1e-12)
            return q + (tau - (y <= q).astype(float)) / f_q
        if quantile_convention in ("dineq", "rifreg"):
            # Both R packages: Hmisc::wtd.quantile and stats::density at the
            # quantile (bw.nrd0, Gaussian, 512-point FFT grid). They differ
            # only in the indicator -- dineq::rif uses y < q, rifreg
            # (and ddecompose, built on it) y <= q -- which matters only for
            # observations tied with q.
            q = float(weighted_quantile_hmisc(y, tau, w=w))
            f_q = max(kde_at_dineq(y, q, w=w), 1e-12)
            below = (y < q) if quantile_convention == "dineq" else (y <= q)
            return q + (tau - below.astype(float)) / f_q
        if quantile_convention == "rifhdreg":
            return _rif_quantile_rifhdreg(y, tau, w, _NORMAL_IQR)
        raise MethodIncompatibility(
            "quantile_convention must be 'statspai', 'dineq', 'rifreg' or 'rifhdreg'",
            recovery_hint=(
                "Use quantile_convention='statspai', 'dineq', 'rifreg' or 'rifhdreg'."
            ),
            diagnostics={"quantile_convention": quantile_convention},
        )
    if stat == "mean":
        return cast(np.ndarray, y.copy())
    if stat == "variance":
        mu = float(np.average(y, weights=w))
        return cast(np.ndarray, (y - mu) ** 2)
    if stat == "std":
        mu = float(np.average(y, weights=w))
        s2 = float(np.average((y - mu) ** 2, weights=w))
        s = np.sqrt(max(s2, 1e-12))
        return cast(np.ndarray, s + ((y - mu) ** 2 - s2) / (2 * s))
    if stat == "log_var":
        ly = np.log(np.clip(y, 1e-12, None))
        mu = float(np.average(ly, weights=w))
        return cast(np.ndarray, (ly - mu) ** 2)
    if stat == "iqr":
        if quantile_convention == "rifhdreg":
            upper = _rif_quantile_rifhdreg(y, 0.75, w, 1.349)
            lower = _rif_quantile_rifhdreg(y, 0.25, w, 1.349)
            return cast(np.ndarray, upper - lower)
        return cast(
            np.ndarray,
            influence_function(
                y,
                "quantile",
                tau=0.75,
                w=w,
                quantile_convention=quantile_convention,
            )
            - influence_function(
                y,
                "quantile",
                tau=0.25,
                w=w,
                quantile_convention=quantile_convention,
            ),
        )
    if stat == "gini":
        # RIF of the plug-in (population) Gini, as dineq::rif(method="gini"):
        #   RIF = 1 + (1 - G) y / mu - (2 / mu) (y (1 - p) + GL(y)),
        # p the inclusive weighted ECDF and GL the generalised Lorenz
        # ordinate. With this ECDF the sample mean of the RIF is exactly G.
        # Before 1.28.0 this used the midpoint ECDF together with the
        # n/(n-1)-inflated Gini, so the RIF averaged to neither Gini
        # (0.10405 against 0.10442 on cps_wage) and RIF-regression
        # coefficients were off by up to 1% relative.
        order = np.argsort(y, kind="stable")
        y_s = y[order]
        w_s = w[order] / w.sum()
        mu = float(np.sum(w_s * y_s))
        if mu <= 0:
            return np.full_like(y, np.nan)
        p = np.cumsum(w_s)
        GL = np.cumsum(w_s * y_s)
        G = gini_population(y, w)
        rif_sorted = 1.0 + (1.0 - G) * y_s / mu - (2.0 / mu) * (y_s * (1.0 - p) + GL)
        rif_orig = np.empty_like(rif_sorted)
        rif_orig[order] = rif_sorted
        return cast(np.ndarray, rif_orig)
    if stat == "theil_t":
        yp = np.clip(y, 1e-12, None)
        mu = float(np.average(yp, weights=w))
        if mu <= 0:
            return np.full_like(y, np.nan)  # pragma: no cover
        s = yp / mu
        T = float(np.average(s * np.log(s), weights=w))
        return cast(np.ndarray, s * np.log(s) - (s - 1.0) * (T + 1.0))
    if stat == "theil_l":
        yp = np.clip(y, 1e-12, None)
        mu = float(np.average(yp, weights=w))
        if mu <= 0:
            return np.full_like(y, np.nan)  # pragma: no cover
        return cast(np.ndarray, (yp / mu - 1.0) - (np.log(yp) - np.log(mu)))
    if stat == "atkinson":
        yp = np.clip(y, 1e-12, None)
        mu = float(np.average(yp, weights=w))
        if mu <= 0:
            return np.full_like(y, np.nan)  # pragma: no cover
        mean_log = float(np.average(np.log(yp), weights=w))
        geo_mean = np.exp(mean_log)
        A1 = 1.0 - geo_mean / mu
        return cast(
            np.ndarray,
            A1 + (geo_mean / mu) * ((yp - mu) / mu - (np.log(yp) - mean_log)),
        )
    raise MethodIncompatibility(
        f"unknown statistic {stat!r}",
        recovery_hint=(
            "Use a supported statistic such as 'mean', 'quantile', 'gini', "
            "'theil_t', 'theil_l', or 'atkinson'."
        ),
        diagnostics={"stat": stat},
    )


# ════════════════════════════════════════════════════════════════════════
# DataFrame / formula parsing
# ════════════════════════════════════════════════════════════════════════


def parse_formula(formula: str) -> Tuple[str, list[str]]:
    """'y ~ x1 + x2 + x3' -> ('y', ['x1', 'x2', 'x3'])."""
    if "~" not in formula:
        raise MethodIncompatibility(
            "formula must contain '~'",
            recovery_hint="Use a formula such as 'y ~ x1 + x2'.",
            diagnostics={"formula": formula},
        )
    dep, rhs = [s.strip() for s in formula.split("~", 1)]
    indep = [v.strip() for v in rhs.split("+") if v.strip() and v.strip() != "1"]
    return dep, indep


def prepare_frame(
    data: pd.DataFrame,
    cols: Sequence[str],
    weights: Optional[Union[str, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Select columns, drop NA, extract weights vector."""
    data = data.copy()
    cols = list(cols)
    if weights is not None and isinstance(weights, str):
        use_cols = list(dict.fromkeys(cols + [weights]))
    else:
        use_cols = list(dict.fromkeys(cols))
    missing = [col for col in use_cols if col not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(missing, list(data.columns))
    df = data[use_cols].dropna()
    if weights is None:
        w_out = np.ones(len(df), dtype=float)
    elif isinstance(weights, str):
        w_out = df[weights].to_numpy(dtype=float)
        df = df.drop(columns=[weights])
    else:
        w_out = np.asarray(weights, dtype=float).ravel()
        if len(w_out) != len(df):
            # Likely the user passed original-length weights; align by index
            raise MethodIncompatibility(
                "weights array length does not match data.",
                recovery_hint=(
                    "Pass weights already aligned to the cleaned analysis "
                    "frame or use a weight column name."
                ),
                diagnostics={"n_weights": len(w_out), "n_rows": len(df)},
            )
    return df, w_out


def rescale_share_weights(
    w: np.ndarray, groups: Sequence[np.ndarray], function: str
) -> np.ndarray:
    """Weights averaging one when those of a group sum to one or less.

    ``Hmisc::wtd.quantile``, ``Hmisc::wtd.var`` and Stata's ``rifhdreg`` read
    ``sum(w)`` as a number of observations and use ``sum(w) - 1``. Weights
    given as shares then mean "at most one observation": the reference
    programs return a missing value, a negative variance or an extrapolated
    quantile. Only the scale is at fault, so it is repaired, with a warning.
    Other weights are returned untouched, because the scale is part of what
    these programs compute.
    """
    smallest = min(float(w[m].sum()) for m in groups)
    if not 0.0 < smallest <= 1.0 + 1e-9:
        return w
    warnings.warn(
        f"{function}: the weights of a group sum to one or less, but this "
        "convention reads their sum as a number of observations; they were "
        "rescaled to average one.",
        UserWarning,
        stacklevel=3,
    )
    return cast(np.ndarray, w * (len(w) / w.sum()))


def averaged_inverse_cdf(sample: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Equal-weight Hyndman-Fan type-2 quantile (``mm_quantile`` default).

    ``Q(p) = X_(j)`` with ``j - 1 < pN < j``, and ``(X_(j) + X_(j+1)) / 2``
    when ``pN = j`` exactly. Written out because ``np.quantile``'s
    ``method=`` keyword needs numpy >= 1.22 and the package supports 1.20.
    """
    s = np.sort(np.asarray(sample, dtype=float))
    N = len(s)
    h = np.asarray(taus, dtype=float) * N
    k = np.floor(h).astype(int)
    tie = h == k
    hi = np.clip(k, 0, N - 1)  # X_(k+1) in 1-based order
    lo = np.clip(k - 1, 0, N - 1)  # X_(k)
    return np.where(tie, 0.5 * (s[lo] + s[hi]), s[hi])


#: Quantile rules of the simulated / pooled counterfactual distributions.
POOL_CONVENTIONS = ("statspai", "counterfactual")
_COUNTERFACTUAL_TRIMMING = 0.005


def check_pool_convention(value: str, function: str) -> None:
    if value not in POOL_CONVENTIONS:
        raise MethodIncompatibility(
            f"{function}: quantile_convention must be one of "
            f"{list(POOL_CONVENTIONS)}, got {value!r}."
        )


def counterfactual_quantile(
    pool: np.ndarray, taus: np.ndarray, weight: float
) -> np.ndarray:
    """Quantiles as R ``Counterfactual`` (``method = "qr"``) reports them.

    Found by experiment (1.1, unequal groups, several ``nreg`` and
    ``trimming``): the package adds its ``trimming`` constant to every fitted
    value and gives each of them ``weight``, one over the number of rows of
    both groups. The weights then sum to ``n``, are read as counts, and the
    ``p``-quantile is interpolated at position ``1 + (n - 1) p``. A position
    is found in the running sum of the weights; that sum is taken in the same
    order here, so that it falls on the same side of an integer.
    """
    v = np.sort(np.asarray(pool, dtype=float)) + _COUNTERFACTUAL_TRIMMING
    cum = np.cumsum(np.full(len(v), weight))
    n = cum[-1]
    order = 1.0 + (n - 1.0) * np.asarray(taus, dtype=float)
    low = np.maximum(np.floor(order), 1.0)
    high = np.minimum(low + 1.0, n)
    frac = order % 1.0

    def at(position: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(cum, position, side="left")
        return np.asarray(v[np.minimum(idx, len(v) - 1)])

    return np.asarray((1.0 - frac) * at(low) + frac * at(high))
