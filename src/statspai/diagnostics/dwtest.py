"""Durbin-Watson test with an exact or a normal-approximation p-value.

Under normal errors the Durbin-Watson statistic ``d = e'Ae / e'e`` of the
least-squares residuals ``e = M y`` is a ratio of quadratic forms in the
same normal vector. With ``Q`` an orthonormal basis of the residual space
(``n - k`` columns), ``d = w'(Q'AQ)w / w'w`` with ``w ~ N(0, I)``, so

``P(d < d0) = P(sum_i (nu_i - d0) w_i^2 < 0)``

where ``nu_i`` are the eigenvalues of ``Q'AQ``. That probability of a
weighted sum of chi-square(1) variables is computed by Imhof's inversion
of its characteristic function. For long series the mean and variance of
``d`` give a normal approximation, R's ``lmtest::dwtest(exact=FALSE)``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .._deferred import integrate, stats
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._estat_regression import _arrays, _decision, weights_of

__all__ = ["dwtest", "dw_pvalue"]

_ALTERNATIVES = ("greater", "two-sided", "less")


def _dw_matrix_products(X: np.ndarray) -> Tuple[float, float]:
    """``tr(MA)`` and ``tr(MAMA)`` without forming the n x n matrices.

    ``A`` is the Durbin-Watson tridiagonal matrix (``e'Ae`` is the sum of
    squared first differences) and ``M = I - X (X'X)^{-1} X'``.
    """
    n = X.shape[0]
    q, _ = np.linalg.qr(X)  # orthonormal basis of col(X), n x k
    aq = np.empty_like(q)  # A q, column by column
    aq[1:-1] = 2.0 * q[1:-1] - q[:-2] - q[2:]
    aq[0] = q[0] - q[1]
    aq[-1] = q[-1] - q[-2]
    b = q.T @ aq  # Q'AQ, k x k
    tr_a = 2.0 * (n - 1)
    # tr(A^2) = sum of squared entries of A: rows sum to 2 at the ends and
    # to 1 + 4 + 1 inside
    tr_a2 = 4.0 + 6.0 * (n - 2)
    tr_ma = tr_a - float(np.trace(b))
    # tr(MAMA) = tr(A^2) - 2 tr(Q'A^2Q) + tr((Q'AQ)^2)
    tr_mama = tr_a2 - 2.0 * float(np.sum(aq * aq)) + float(np.sum(b * b))
    return tr_ma, tr_mama


def _imhof_lower(lam: np.ndarray) -> float:
    """``P(sum_j lam_j * chi2_1 < 0)`` by Imhof's (1961) formula.

    ``P(Q > 0) = 1/2 + (1/pi) int_0^inf sin(theta(u)) / (u rho(u)) du`` with
    ``theta(u) = 1/2 sum atan(lam_j u)`` and
    ``rho(u) = prod (1 + lam_j^2 u^2)^(1/4)``.
    """
    scale = float(np.max(np.abs(lam)))
    lam = lam / scale

    def integrand(u: float) -> float:
        if u == 0.0:
            return 0.5 * float(np.sum(lam))
        lu = lam * u
        theta = 0.5 * float(np.sum(np.arctan(lu)))
        log_rho = 0.25 * float(np.sum(np.log1p(lu * lu)))
        return math.sin(theta) / (u * math.exp(log_rho))

    # the integrand decays like u^(-1 - m/2); split at a point past which
    # the tail is negligible and integrate the oscillating head piecewise
    total = 0.0
    edges = [0.0, 1.0, 5.0, 25.0, 125.0, 625.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        val, _ = integrate.quad(
            integrand, lo, hi, limit=500, epsabs=1e-13, epsrel=1e-12
        )
        total += val
    tail, _ = integrate.quad(
        integrand, edges[-1], np.inf, limit=500, epsabs=1e-13, epsrel=1e-12
    )
    total += tail
    upper = 0.5 + total / math.pi
    return float(min(max(1.0 - upper, 0.0), 1.0))


def dw_pvalue(
    resid: np.ndarray,
    X: np.ndarray,
    alternative: str = "greater",
    exact: Optional[bool] = None,
) -> Dict[str, Any]:
    """Durbin-Watson statistic and p-value from residuals and the design.

    Parameters
    ----------
    resid : np.ndarray
        Least-squares residuals of ``y`` on ``X``, in time order.
    X : np.ndarray
        The design matrix of the regression (with its constant column).
    alternative : {"greater", "two-sided", "less"}, default "greater"
        ``"greater"``: positive first-order autocorrelation (small ``d``).
    exact : bool, optional
        ``True``: Imhof's exact distribution under normal errors;
        ``False``: the normal approximation. ``None`` uses the exact one
        below 100 observations, R's ``lmtest::dwtest`` rule.

    Returns
    -------
    dict
        ``statistic``, ``pvalue``, ``method`` (``"exact"`` or ``"normal"``),
        ``mean`` and ``variance`` of ``d`` under the null.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.column_stack([np.ones(30), np.arange(30.0)])
    >>> e = np.sin(np.arange(30.0))
    >>> e = e - X @ np.linalg.lstsq(X, e, rcond=None)[0]
    >>> out = dw_pvalue(e, X)
    >>> out["method"]
    'exact'
    """
    alt = str(alternative).strip().lower().replace(".", "-").replace("_", "-")
    if alt not in _ALTERNATIVES:
        raise MethodIncompatibility(
            f"dwtest: alternative must be one of {_ALTERNATIVES}, got "
            f"{alternative!r}.",
            recovery_hint="'greater' tests positive autocorrelation.",
        )
    e = np.asarray(resid, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n = e.shape[0]
    if X.shape[0] != n:
        raise MethodIncompatibility(
            f"dwtest: the design has {X.shape[0]} rows and the residuals {n}.",
            recovery_hint="Pass the residuals of the regression on X.",
        )
    if not (np.isfinite(e).all() and np.isfinite(X).all()):
        raise MethodIncompatibility(
            "dwtest: the residuals or the design have missing values.",
            recovery_hint="Use the estimation sample of the fit.",
        )
    k = int(_matrix_rank(X))
    if n - k < 2:
        raise DataInsufficient(
            f"dwtest: {n} observations and {k} coefficients leave fewer than "
            "two residual degrees of freedom.",
            recovery_hint="The test needs a longer series.",
        )
    ss = float(e @ e)
    if not ss > 0.0:
        raise DataInsufficient(
            "dwtest: the residuals are all zero (an exact fit); d is undefined.",
            recovery_hint="Check the model.",
        )
    d = float(np.sum(np.diff(e) ** 2) / ss)
    if k < X.shape[1]:
        # drop collinear columns: the residual space is what matters
        X = _independent_columns(X, k)
    tr_ma, tr_mama = _dw_matrix_products(X)
    m = n - k
    mean = tr_ma / m
    var = 2.0 * (m * tr_mama - tr_ma**2) / (m * m * (m + 2.0))
    use_exact = (n < 100) if exact is None else bool(exact)
    if use_exact:
        q_full, _ = np.linalg.qr(X, mode="complete")
        q2 = q_full[:, k:]
        aq2 = np.empty_like(q2)
        aq2[1:-1] = 2.0 * q2[1:-1] - q2[:-2] - q2[2:]
        aq2[0] = q2[0] - q2[1]
        aq2[-1] = q2[-1] - q2[-2]
        nu = np.linalg.eigvalsh(q2.T @ aq2)
        lower = _imhof_lower(nu - d)
        method = "exact"
    else:
        lower = float(stats.norm.cdf(d, loc=mean, scale=math.sqrt(var)))
        method = "normal"
    upper = 1.0 - lower
    pvalue = {"greater": lower, "less": upper, "two-sided": 2.0 * min(lower, upper)}[
        alt
    ]
    return {
        "statistic": d,
        "pvalue": float(min(pvalue, 1.0)),
        "method": method,
        "mean": float(mean),
        "variance": float(var),
        "alternative": alt,
        "n": int(n),
        "k": int(k),
    }


def _independent_columns(X: np.ndarray, k: int) -> np.ndarray:
    """The ``k`` linearly independent columns of ``X`` (pivoted QR)."""
    from scipy.linalg import qr

    _, _, piv = qr(X, mode="economic", pivoting=True)
    return np.asarray(X[:, np.sort(piv[:k])])


def dwtest(
    result: Any,
    alternative: str = "greater",
    exact: Optional[bool] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Durbin-Watson test for first-order autocorrelation, with a p-value.

    R's ``lmtest::dwtest``. The statistic is Stata's ``estat dwatson``;
    Stata reports no p-value.

    Parameters
    ----------
    result : EconometricResults
        An unweighted linear fit from :func:`statspai.regress`, its rows in
        time order.
    alternative : {"greater", "two-sided", "less"}, default "greater"
        ``"greater"``: positive autocorrelation, ``d`` below its null mean
        (R's default); ``"less"``: negative autocorrelation;
        ``"two-sided"`` doubles the smaller tail.
    exact : bool, optional
        ``True``: the exact distribution of ``d`` under normal errors, by
        Imhof's numerical inversion of the characteristic function.
        ``False``: a normal distribution with the exact null mean and
        variance of ``d``. ``None`` (default): exact below 100
        observations, as R does.
    alpha : float, default 0.05
        Level of the decision text.

    Returns
    -------
    dict
        ``test``, ``statistic`` (d), ``pvalue``, ``alternative``,
        ``method`` (``"exact"`` / ``"normal"``), ``mean`` and ``variance``
        of ``d`` under the null, ``n``, ``k``, ``statistic_label`` and
        ``interpretation``.

    Raises
    ------
    MethodIncompatibility
        A non-linear or weighted fit, or an unknown ``alternative``.
    DataInsufficient
        Fewer than two residual degrees of freedom.

    Notes
    -----
    R computes the exact p-value with Pan's algorithm and 15 iterations by
    default. That agrees with the Imhof value used here to about 1e-9 in
    short series; in long series (above 100 observations or so) Pan's
    algorithm with 15 iterations can be far off (0.273 against an exact
    0.000174 in a regression with ``n = 150``), which is why R switches to
    the normal approximation there. ``exact=True`` here stays accurate at
    any length; it needs the eigenvalues of an ``(n - k)`` square matrix.

    The exact distribution assumes normal, homoskedastic errors and
    regressors that are fixed (no lagged dependent variable; use
    ``sp.estat(result, 'durbinalt')`` or ``'bgodfrey'`` then).

    References
    ----------
    imhof1961computing

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> e = np.zeros(60)
    >>> for t in range(1, 60):
    ...     e[t] = 0.7 * e[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"x": rng.normal(size=60)})
    >>> df["y"] = 1 + df["x"] + e
    >>> out = sp.dwtest(sp.regress("y ~ x", data=df))
    >>> out["method"], bool(out["pvalue"] < 0.01)
    ('exact', True)
    """
    X, _, e, _ = _arrays(result)
    w, _ = weights_of(result)
    if w is not None:
        raise MethodIncompatibility(
            "dwtest: not available after a weighted fit; the null "
            "distribution is that of unweighted least-squares residuals.",
            recovery_hint="Refit without weights to run this test.",
        )
    out = dw_pvalue(e, X, alternative=alternative, exact=exact)
    reject = {
        "greater": "positive first-order autocorrelation",
        "less": "negative first-order autocorrelation",
        "two-sided": "first-order autocorrelation",
    }[out["alternative"]]
    out.update(
        {
            "test": "Durbin-Watson test",
            "statistic_label": "d",
            "interpretation": _decision(
                out["pvalue"], alpha, reject, "no evidence of " + reject
            ),
        }
    )
    return out
