"""
Local polynomial regression (lpoly).

Non-parametric estimation of conditional mean E[Y|X=x] using
local polynomial fitting with kernel weights.

Equivalent to Stata's ``lpoly`` and R's ``locpol``.

References
----------
Fan, J. & Gijbels, I. (1996).
"Local Polynomial Modelling and Its Applications."
*Chapman & Hall/CRC Monographs on Statistics & Applied Probability*.
"""

from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility


class LPolyResult(ResultProtocolMixin):
    """Results from local polynomial regression.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(5)
    >>> x = rng.uniform(0, 10, 300)
    >>> y = np.sin(x) + rng.normal(0, 0.3, 300)
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> res = sp.lpoly(df, y="y", x="x", degree=1)
    >>> type(res).__name__
    'LPolyResult'
    >>> res.degree
    1
    >>> bool(res.bandwidth > 0)
    True
    """

    def __init__(
        self,
        grid: np.ndarray,
        fitted: np.ndarray,
        se: np.ndarray,
        ci_lower: np.ndarray,
        ci_upper: np.ndarray,
        bandwidth: float,
        degree: int,
        kernel: str,
        n: int,
        data_x: np.ndarray,
        data_y: np.ndarray,
    ) -> None:
        self.grid = grid
        self.fitted = fitted
        self.se = se
        self.ci_lower = ci_lower
        self.ci_upper = ci_upper
        self.bandwidth = bandwidth
        self.degree = degree
        self.kernel = kernel
        self.n = n
        self._data_x = data_x
        self._data_y = data_y

    def summary(self) -> str:
        lines = [
            "Local Polynomial Regression",
            "=" * 50,
            f"Kernel: {self.kernel:<20s} Degree: {self.degree}",
            f"Bandwidth: {self.bandwidth:.4f}{' ':>10s} N: {self.n}",
            f"Grid points: {len(self.grid)}",
            "=" * 50,
        ]
        return "\n".join(lines)

    def plot(
        self,
        ax: Any = None,
        scatter: bool = True,
        ci: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Plot the local polynomial fit with optional scatter and CI."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))

        if scatter:
            ax.scatter(
                self._data_x, self._data_y, alpha=0.3, s=10, color="gray", label="Data"
            )

        ax.plot(
            self.grid,
            self.fitted,
            color="steelblue",
            lw=2,
            label=f"lpoly (degree={self.degree})",
        )

        if ci:
            ax.fill_between(
                self.grid,
                self.ci_lower,
                self.ci_upper,
                alpha=0.2,
                color="steelblue",
                label="95% CI",
            )

        ax.set_xlabel(kwargs.get("xlabel", "X"))
        ax.set_ylabel(kwargs.get("ylabel", "Y"))
        ax.set_title(kwargs.get("title", "Local Polynomial Regression"))
        ax.legend()
        return ax


def _kernel_fn(u: np.ndarray, kernel: str = "epanechnikov") -> np.ndarray:
    """Evaluate kernel function at u."""
    if kernel == "epanechnikov":
        return np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0.0)
    elif kernel == "gaussian":
        return np.asarray(stats.norm.pdf(u), dtype=float)
    elif kernel == "uniform":
        # open interval, as Stata's rectangle kernel: |u| = 1 gets no weight
        return np.where(np.abs(u) < 1, 0.5, 0.0)
    elif kernel == "epan":
        # Stata's default "epanechnikov": unit variance, support |u| < sqrt(5)
        return np.where(
            np.abs(u) < np.sqrt(5.0), 0.75 * (1 - u**2 / 5.0) / np.sqrt(5.0), 0.0
        )
    elif kernel == "triangular":
        return np.where(np.abs(u) <= 1, 1 - np.abs(u), 0.0)
    elif kernel == "biweight":
        return np.where(np.abs(u) <= 1, (15 / 16) * (1 - u**2) ** 2, 0.0)
    else:
        raise ValueError(f"Unknown kernel: {kernel}")


def _silverman_bandwidth(x: np.ndarray) -> float:
    """Silverman's rule-of-thumb bandwidth."""
    n = len(x)
    iqr_val = stats.iqr(x)
    std_val = np.std(x, ddof=1)
    sigma = min(std_val, iqr_val / 1.349) if iqr_val > 0 else std_val
    if sigma == 0:
        sigma = 1.0  # constant data fallback
    return float(1.06 * sigma * n ** (-1 / 5))


def _local_poly_fit(
    x0: float,
    x: np.ndarray,
    y: np.ndarray,
    h: float,
    degree: int,
    kernel: str,
    pilot: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Fit local polynomial at a single point x0.

    Returns (estimate, standard_error). With ``pilot`` set, the standard
    error is Stata ``lpoly``'s: ``[(X'WX)^-1 X'W^2X (X'WX)^-1]_00 s2``,
    where ``s2`` is the normalised weighted residual sum of squares of a
    degree ``p + 2`` local fit with bandwidth ``pilot``,
    ``sum w r^2 / (tr W - tr((X'WX)^-1 X'W^2X))``. Otherwise it is the
    heteroskedasticity-robust sandwich with an ``m / (m - p - 1)`` factor
    (``m`` = observations with positive kernel weight).
    """
    if h <= 0 or not np.isfinite(h):
        raise ValueError("bandwidth must be a positive finite number")

    u = (x - x0) / h
    w = _kernel_fn(u, kernel) / h

    # Only use points with non-zero weight
    mask = w > 0
    if mask.sum() < degree + 1:
        return np.nan, np.nan

    x_local = x[mask] - x0
    y_local = y[mask]
    w_local = w[mask]

    # Design matrix: [1, (x-x0), (x-x0)^2, ..., (x-x0)^p]
    X = np.column_stack([x_local**j for j in range(degree + 1)])
    try:
        XtWX = X.T @ (w_local[:, None] * X)
        XtWy = X.T @ (w_local * y_local)
        beta = np.linalg.solve(XtWX, XtWy)
    except np.linalg.LinAlgError:
        return np.nan, np.nan

    # Estimate is beta[0] (the intercept = E[Y|X=x0])
    fitted = beta[0]

    # Kernel weights are smoothing weights, not inverse-variance weights.
    # Use the local-polynomial sandwich meat X' W diag(e^2) W X.
    resid = y_local - X @ beta
    try:
        bread = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        bread = np.linalg.pinv(XtWX)

    if pilot is not None:
        s2 = _pilot_residual_variance(x0, x, y, pilot, degree + 2, kernel)
        meat = X.T @ ((w_local**2)[:, None] * X)
        vcov = s2 * bread @ meat @ bread
    else:
        df = mask.sum() - (degree + 1)
        correction = mask.sum() / df if df > 0 else 1.0
        meat = X.T @ ((w_local**2 * resid**2)[:, None] * X)
        vcov = correction * bread @ meat @ bread
    se = np.sqrt(max(vcov[0, 0], 0.0))

    return float(fitted), float(se)


def _pilot_residual_variance(
    x0: float,
    x: np.ndarray,
    y: np.ndarray,
    h: float,
    degree: int,
    kernel: str,
) -> float:
    """Normalised weighted RSS of a local fit (Stata lpoly's sigma^2(x0))."""
    w = _kernel_fn((x - x0) / h, kernel) / h
    mask = w > 0
    if mask.sum() <= degree + 1:
        return float("nan")
    xl = x[mask] - x0
    wl = w[mask]
    X = np.column_stack([xl**j for j in range(degree + 1)])
    A = X.T @ (wl[:, None] * X)
    try:
        beta = np.linalg.solve(A, X.T @ (wl * y[mask]))
        lev = np.linalg.solve(A, X.T @ ((wl**2)[:, None] * X))
    except np.linalg.LinAlgError:
        return float("nan")
    r = y[mask] - X @ beta
    return float(np.sum(wl * r * r) / (np.sum(wl) - np.trace(lev)))


def lpoly(
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[str] = None,
    bandwidth: Optional[float] = None,
    degree: int = 1,
    kernel: str = "epanechnikov",
    n_grid: int = 100,
    grid: Optional[np.ndarray] = None,
    ci: bool = True,
    alpha: float = 0.05,
    se_method: str = "robust",
    pwidth: Optional[float] = None,
) -> LPolyResult:
    """
    Local polynomial regression.

    Equivalent to Stata's ``lpoly y x`` and R's ``locpol()``.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Dependent variable name.
    x : str
        Independent variable name.
    bandwidth : float, optional
        Kernel bandwidth. If None, uses Silverman's rule-of-thumb.
    degree : int, default 1
        Polynomial degree (0=Nadaraya-Watson, 1=local linear,
        2=local quadratic).
    kernel : str, default 'epanechnikov'
        Kernel function: 'epanechnikov', 'epan', 'gaussian', 'uniform',
        'triangular', 'biweight'. In Stata's names: ``'epanechnikov'`` is
        ``epan2`` (``0.75 (1 - u^2)`` on ``|u| < 1``), ``'epan'`` is Stata's
        default ``epanechnikov`` (unit variance, ``|u| < sqrt(5)``),
        ``'uniform'`` is ``rectangle`` (``|u| < 1``, the end points
        excluded), ``'triangular'`` is ``triangle``.

        .. versionadded:: 1.48
           ``'epan'``.
    n_grid : int, default 100
        Number of evaluation grid points.
    grid : np.ndarray, optional
        Custom evaluation grid. Overrides n_grid.
    ci : bool, default True
        Compute confidence intervals.
    alpha : float, default 0.05
        Significance level for CI.
    se_method : {"robust", "stata"}, default "robust"
        ``"robust"``: heteroskedasticity-robust sandwich
        ``(X'WX)^-1 X'W diag(e^2) W X (X'WX)^-1`` times ``m / (m - p - 1)``.
        ``"stata"``: Stata ``lpoly``'s standard error, which plugs a local
        residual variance from a degree ``p + 2`` fit with pilot bandwidth
        ``pwidth`` into ``(X'WX)^-1 X'W^2X (X'WX)^-1``.
    pwidth : float, optional
        Pilot bandwidth for ``se_method="stata"`` (required; Stata's
        default of 1.5 x its rule-of-thumb bandwidth is not implemented).

    Notes
    -----
    The kernels other than ``'gaussian'`` and ``'epan'`` have support
    (-1, 1) (``'epanechnikov'`` is Stata's ``epan2``); with the same
    ``bandwidth``, ``degree``, kernel and grid the fitted values are Stata
    ``lpoly``'s. Stata's defaults differ: degree 0, the unit-variance
    ``epanechnikov`` kernel (``kernel='epan'`` here) and a rule-of-thumb
    bandwidth, which is not implemented (the default here is Silverman's
    rule, so pass Stata's ``r(bwidth)`` as ``bandwidth`` to reproduce it).

    .. versionchanged:: 1.48
       ``'uniform'`` gives no weight to points exactly one bandwidth away
       (``|u| = 1``), as Stata's ``rectangle``; it used to include them.

    Returns
    -------
    LPolyResult
        Results with fitted values, SE, CI, and plot method.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.cps_wage()
    >>> result = sp.lpoly(df, y='log_wage', x='experience')
    >>> type(result).__name__
    'LPolyResult'
    >>> bool(result.bandwidth > 0)
    True
    >>> fig, ax = None, result.plot()  # doctest: +SKIP
    """
    if data is None:
        raise ValueError("sp.lpoly: data is required")
    if y is None or x is None:
        raise ValueError("y and x are required")
    if degree < 0:
        raise ValueError("degree must be non-negative")
    if n_grid <= 0:
        raise ValueError("sp.lpoly: n_grid must be positive")
    if bandwidth is not None and (bandwidth <= 0 or not np.isfinite(bandwidth)):
        raise ValueError("sp.lpoly: bandwidth must be a positive finite number")
    if se_method not in ("robust", "stata"):
        raise MethodIncompatibility("se_method must be 'robust' or 'stata'")
    try:
        alpha_ok = bool(0.0 < float(alpha) < 1.0)
    except (TypeError, ValueError):
        alpha_ok = False
    if not alpha_ok:
        raise MethodIncompatibility(
            f"alpha must lie strictly between 0 and 1; got {alpha!r}.",
            recovery_hint="Use alpha=0.05 for 95% intervals.",
        )
    if se_method == "stata" and (
        pwidth is None or not np.isfinite(pwidth) or pwidth <= 0
    ):
        raise MethodIncompatibility("se_method='stata' needs a positive pwidth")

    y_data = data[y].values.astype(float)
    x_data = data[x].values.astype(float)

    # Drop missing
    valid = np.isfinite(y_data) & np.isfinite(x_data)
    y_data = y_data[valid]
    x_data = x_data[valid]
    n = len(y_data)

    if n == 0:
        raise ValueError(
            "sp.lpoly: data has no finite observations after dropping missing values"
        )

    if bandwidth is None:
        bandwidth = _silverman_bandwidth(x_data)

    if grid is None:
        grid = np.linspace(x_data.min(), x_data.max(), n_grid)
    else:
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 1 or len(grid) == 0 or not np.all(np.isfinite(grid)):
            raise ValueError(
                "sp.lpoly: grid must be a non-empty one-dimensional finite array"
            )

    fitted = np.empty(len(grid))
    se = np.empty(len(grid))

    for i, x0 in enumerate(grid):
        fitted[i], se[i] = _local_poly_fit(
            x0,
            x_data,
            y_data,
            bandwidth,
            degree,
            kernel,
            pilot=pwidth if se_method == "stata" else None,
        )

    # Confidence intervals
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lower = fitted - z_crit * se
    ci_upper = fitted + z_crit * se

    return LPolyResult(
        grid=grid,
        fitted=fitted,
        se=se,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        bandwidth=bandwidth,
        degree=degree,
        kernel=kernel,
        n=n,
        data_x=x_data,
        data_y=y_data,
    )
