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

from math import factorial
from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._critical import level_label
from ..core._linalg import pinv as _pinv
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
        deriv: int = 0,
        alpha: float = 0.05,
    ) -> None:
        self.alpha = alpha  # the intervals have level 1 - alpha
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
        # order of the derivative held in ``fitted`` (0: the regression)
        self.deriv = deriv
        # pilot bandwidth of the Stata standard errors (set by lpoly)
        self.pwidth: Optional[float] = None

    def summary(self) -> str:
        lines = [
            "Local Polynomial Regression",
            "=" * 50,
            f"Kernel: {self.kernel:<20s} Degree: {self.degree}",
            f"Bandwidth: {self.bandwidth:.4f}{' ':>10s} N: {self.n}",
            f"Grid points: {len(self.grid)}",
        ]
        if self.deriv:
            lines.append(f"Derivative of order {self.deriv}")
        lines.append("=" * 50)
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

        if scatter and not self.deriv:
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
                label=f"{level_label(self.alpha)} CI",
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
    elif kernel == "triweight":
        return np.where(np.abs(u) <= 1, (35 / 32) * (1 - u**2) ** 3, 0.0)
    elif kernel in ("raised_cosine", "parzen"):
        # Stata's "cosine" (support |u| < 1/2) and "parzen"
        from .kdensity import _kernel_fn as density_kernel

        return density_kernel(u, kernel)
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


# Stata lpoly evaluates the kernel constant C_{0,p}(K) of its rule-of-thumb
# bandwidth by the trapezoidal rule on a fixed grid: 81 points on [-1, 1]
# for the kernels with support (-1, 1), 101 points on [-sqrt(5), sqrt(5)]
# for its unit-variance Epanechnikov and on [-5, 5] for the Gaussian. The
# grids were identified from Stata 18's r(bwidth) (agreement 1e-12 for
# degree 1 on several data sets); the exact integrals differ from these by
# up to 1.3% (rectangle kernel), so they are not used.
_ROT_GRIDS = {
    "gaussian": (5.0, 101),
    "epan": (float(np.sqrt(5.0)), 101),
}


def _rot_kernel_constant(kernel: str, p: int) -> float:
    """``C_{0,p}(K) = [((p+1)!)^2 R(K*) / (2 (p+1) mu_{p+1}(K*)^2)]^{1/(2p+3)}``
    with ``K*`` the equivalent kernel of a degree ``p`` fit (Fan and
    Gijbels 1996 [@fan1996local]), integrated as Stata does (see ``_ROT_GRIDS``).
    """
    half, m = _ROT_GRIDS.get(kernel, (1.0, 81))
    u = np.linspace(-half, half, m)
    w = np.full(m, u[1] - u[0])
    w[0] = w[-1] = w[0] / 2
    k = _kernel_fn(u, kernel)
    S = np.array(
        [[np.sum(w * u ** (i + j) * k) for j in range(p + 1)] for i in range(p + 1)]
    )
    e0 = np.linalg.solve(S, np.eye(p + 1)[0])
    k_star = (np.vander(u, p + 1, increasing=True) @ e0) * k
    r_k = float(np.sum(w * k_star**2))
    mu = float(np.sum(w * u ** (p + 1) * k_star))
    return float(
        (factorial(p + 1) ** 2 * r_k / (2 * (p + 1) * mu**2)) ** (1 / (2 * p + 3))
    )


def _rot_bandwidth(x: np.ndarray, y: np.ndarray, degree: int, kernel: str) -> float:
    """Stata ``lpoly``'s rule-of-thumb bandwidth ([R] lpoly, Methods and
    formulas, eq. 3): ``C_{0,p}(K) [s2 * 0.9 range(x) / (n int_a^b
    m^{(p+1)}(x)^2 dx)]^{1/(2p+3)}``, where a global polynomial of degree
    ``p + 3`` in ``x`` gives ``m`` and ``s2 = RSS / n``, and ``[a, b]``
    trims 5% of the range of ``x`` at each end. An even ``degree`` uses
    the bandwidth of ``degree + 1``, as Stata does.
    """
    p = degree + 1 if degree % 2 == 0 else degree
    n = x.size
    if n <= p + 4 or np.ptp(x) <= 0:
        raise MethodIncompatibility(
            f"sp.lpoly: the rule-of-thumb bandwidth fits a polynomial of "
            f"degree {p + 3} and needs more than {p + 4} observations with "
            "distinct x.",
            recovery_hint="Pass a numeric bandwidth.",
            diagnostics={"n": int(n), "degree": degree},
        )
    fit = np.polynomial.Polynomial.fit(x, y, p + 3)
    resid = y - fit(x)
    s2 = float(resid @ resid) / n
    lo = float(x.min()) + 0.05 * float(np.ptp(x))
    hi = float(x.max()) - 0.05 * float(np.ptp(x))
    sq = (fit.deriv(p + 1) ** 2).integ()
    curvature = float(sq(hi) - sq(lo))
    # dimensionless: an exact polynomial of degree <= p leaves rounding
    # error of order 1e-30 here
    size = curvature * float(np.ptp(x)) ** (2 * p + 1)
    if not size > 1e-20 * max(float(np.mean(y * y)), 1e-300):
        raise MethodIncompatibility(
            f"sp.lpoly: the fitted polynomial has no derivative of order "
            f"{p + 1}, so the rule-of-thumb bandwidth is infinite (y is a "
            f"polynomial of degree {p} or less in x).",
            recovery_hint="Pass a numeric bandwidth.",
        )
    return float(
        _rot_kernel_constant(kernel, p)
        * (s2 * (hi - lo) / (n * curvature)) ** (1 / (2 * p + 3))
    )


def _local_poly_fit(
    x0: float,
    x: np.ndarray,
    y: np.ndarray,
    h: float,
    degree: int,
    kernel: str,
    pilot: Optional[float] = None,
    deriv: int = 0,
) -> Tuple[float, float]:
    """
    Fit local polynomial at a single point x0.

    With ``deriv = v`` the estimate is ``v! beta_v``, that of the v-th
    derivative, and the standard error below is scaled alike.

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

    # beta[0] (the intercept) is E[Y|X=x0], v! beta[v] its v-th derivative
    scale = float(factorial(deriv))
    fitted = beta[deriv] * scale

    # Kernel weights are smoothing weights, not inverse-variance weights.
    # Use the local-polynomial sandwich meat X' W diag(e^2) W X.
    resid = y_local - X @ beta
    try:
        bread = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        bread = _pinv(XtWX)

    if pilot is not None:
        s2 = _pilot_residual_variance(x0, x, y, pilot, degree + 2, kernel)
        meat = X.T @ ((w_local**2)[:, None] * X)
        vcov = s2 * bread @ meat @ bread
    else:
        df = mask.sum() - (degree + 1)
        correction = mask.sum() / df if df > 0 else 1.0
        meat = X.T @ ((w_local**2 * resid**2)[:, None] * X)
        vcov = correction * bread @ meat @ bread
    se = np.sqrt(max(vcov[deriv, deriv], 0.0)) * scale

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
    bandwidth: Optional[Union[float, str]] = None,
    degree: int = 1,
    kernel: str = "epanechnikov",
    n_grid: int = 100,
    grid: Optional[np.ndarray] = None,
    ci: bool = True,
    alpha: float = 0.05,
    se_method: str = "robust",
    pwidth: Optional[float] = None,
    deriv: int = 0,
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
    bandwidth : float or 'rot', optional
        Kernel bandwidth. If None, uses Silverman's rule-of-thumb.
        ``'rot'``: Stata ``lpoly``'s default rule-of-thumb bandwidth
        ([R] lpoly, after Fan and Gijbels 1996 [@fan1996local]): ``C_{0,p}(K)
        [s2 * 0.9 range(x) / (n int m^{(p+1)}(x)^2 dx)]^{1/(2p+3)}`` with a
        global polynomial of degree ``p + 3`` for ``m`` and ``s2 = RSS /
        n``, the integral over the central 90% of the range of ``x``, and
        for an even ``degree`` the bandwidth of ``degree + 1``. Equals
        Stata's ``r(bwidth)`` to 1e-12 for degree 1 (1e-10 for degree 3)
        for every kernel here, including the kernel constant, which Stata
        integrates numerically (up to 1.3% from the exact integral for
        ``'uniform'``). In Stata and here the rule is not free of the units
        of ``x``: it grows with their 4/5 power, so a regressor in grams
        gets a narrower window than the same one in kilograms. The other
        rules scale with ``x``.

        ``'cv'``: least-squares cross-validation, the minimiser of
        ``(1/n) sum_i (y_i - g_{h,-i}(x_i))^2`` over the leave-one-out
        local fits (R np ``npregbw(bwmethod = "cv.ls")``). ``'aicc'``: the
        corrected AIC of Hurvich, Simonoff and Tsai, ``log s2 + (1 + tr H /
        n) / (1 - (tr H + 2) / n)`` with ``s2`` the mean squared residual
        and ``H`` the smoother matrix at the data (np ``bwmethod =
        "cv.aic"``). Both use ``degree`` and ``kernel`` and search a
        log-spaced grid from 1/50 to 4 times the Silverman bandwidth (at
        least the range of ``x``), refined by Brent's method; a minimum at
        an end of that range warns. A bandwidth at which some local fit is
        not identified (fewer than ``degree + 1`` points with positive
        weight) is excluded.

        ``'dpi'``: the direct plug-in rule of Ruppert, Sheather and Wand
        for the local linear fit (``degree=1``), ``[R(K) s2 (b - a) / (mu2(K)^2
        theta22 n)]^{1/5}`` with the curvature ``theta22 = int m''^2 f``
        estimated by a local cubic and ``s2`` by a local linear fit. R
        ``KernSmooth::dpill`` is the same rule on binned data with pilot
        kernels cut off at four bandwidths, which moves the bandwidth by 1
        to 2% in the test data.

        ``'dpill'``: ``'dpi'`` with that cut-off. With ``kernel='gaussian'``
        it is ``dpill`` on a fine grid (``gridsize=``).

        The bandwidths are those of the regression function. Its
        derivatives need more smoothing (``n^{-1/7}`` for the slope of a
        local linear or quadratic fit); ``sp.npregress(gradient_bandwidth=
        'cv')`` selects one for the slope.

        .. versionadded:: 1.48
           ``'rot'``, ``'cv'``, ``'aicc'``.
        .. versionadded:: 1.53
           ``'dpi'``.
        .. versionadded:: 1.62
           ``'dpill'``.
    degree : int, default 1
        Polynomial degree (0=Nadaraya-Watson, 1=local linear,
        2=local quadratic).
    kernel : str, default 'epanechnikov'
        Kernel function: 'epanechnikov', 'epan', 'gaussian', 'uniform',
        'triangular', 'biweight', 'triweight' (``(35/32) (1 - u^2)^3`` on
        ``|u| <= 1``; not in Stata; added in 1.48). In Stata's names:
        ``'epanechnikov'`` is ``epan2`` (``0.75 (1 - u^2)`` on ``|u| < 1``),
        ``'epan'`` is Stata's default ``epanechnikov`` (unit variance,
        ``|u| < sqrt(5)``), ``'uniform'`` is ``rectangle`` (``|u| < 1``, the end points
        excluded), ``'triangular'`` is ``triangle``, ``'raised_cosine'`` is
        ``cosine`` (``1 + cos(2 pi u)`` on ``|u| < 1/2``) and ``'parzen'``
        is ``parzen``.

        .. versionadded:: 1.64
           ``'raised_cosine'`` and ``'parzen'``.

        .. versionadded:: 1.48
           ``'epan'``.
    n_grid : int, default 100
        Number of evaluation grid points.
    grid : np.ndarray, optional
        Custom evaluation grid. Overrides n_grid.
    ci : bool, default True
        Confidence limits of the fit. With ``False`` ``ci_lower`` and
        ``ci_upper`` are NaN and the plot has no band; ``se`` is kept.
    alpha : float, default 0.05
        Significance level for CI.
    se_method : {"robust", "stata"}, default "robust"
        ``"robust"``: heteroskedasticity-robust sandwich
        ``(X'WX)^-1 X'W diag(e^2) W X (X'WX)^-1`` times ``m / (m - p - 1)``.
        ``"stata"``: Stata ``lpoly``'s standard error, which plugs a local
        residual variance from a degree ``p + 2`` fit with pilot bandwidth
        ``pwidth`` into ``(X'WX)^-1 X'W^2X (X'WX)^-1``.
    pwidth : float, optional
        Pilot bandwidth for ``se_method="stata"``. Default: Stata's, 1.5
        times the rule-of-thumb bandwidth of ``bandwidth='rot'`` (whatever
        ``bandwidth`` is used for the fit).

        .. versionchanged:: 1.48
           Optional; it was required.
    deriv : int, default 0
        Order ``v`` of the derivative to estimate: ``fitted`` and ``se``
        then hold ``v! beta_v`` and its standard error. ``degree`` must be
        at least ``v``; an odd ``degree - v`` (local quadratic for the
        slope) has the smaller bias at the ends of the data.

        .. versionadded:: 1.53

    Notes
    -----
    The kernels other than ``'gaussian'``, ``'epan'`` and
    ``'raised_cosine'`` have support (-1, 1) (``'epanechnikov'`` is Stata's ``epan2``); with the same
    ``bandwidth``, ``degree``, kernel and grid the fitted values are Stata
    ``lpoly``'s. Stata's defaults differ: degree 0, the unit-variance
    ``epanechnikov`` kernel (``kernel='epan'`` here) and its rule-of-thumb
    bandwidth (``bandwidth='rot'`` here; the default here is Silverman's
    rule). ``sp.lpoly(df, y=..., x=..., degree=0, kernel='epan',
    bandwidth='rot', se_method='stata')`` is Stata's ``lpoly y x, se()``.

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
    >>> slope = sp.lpoly(df, y='log_wage', x='experience', degree=2, deriv=1)
    >>> bool(slope.fitted[0] > slope.fitted[-1])  # concave profile
    True
    >>> fig, ax = None, result.plot()  # doctest: +SKIP
    """
    if data is None:
        raise ValueError("sp.lpoly: data is required")
    if y is None or x is None:
        raise ValueError("y and x are required")
    if degree < 0:
        raise ValueError("degree must be non-negative")
    if isinstance(deriv, bool) or int(deriv) != deriv or not 0 <= deriv <= degree:
        raise MethodIncompatibility(
            f"sp.lpoly: deriv must be a whole number from 0 to degree={degree}; "
            f"got {deriv!r}.",
            recovery_hint="A fit of degree p estimates derivatives up to order "
            "p; degree = deriv + 1 is the usual choice.",
        )
    if n_grid <= 0:
        raise ValueError("sp.lpoly: n_grid must be positive")
    if isinstance(bandwidth, str):
        if bandwidth.lower() not in ("rot", "cv", "aicc", "dpi", "dpill"):
            raise MethodIncompatibility(
                f"sp.lpoly: bandwidth must be a number, 'rot', 'cv', 'aicc', "
                f"'dpi' or 'dpill'; got {bandwidth!r}.",
                recovery_hint="bandwidth='rot' is Stata lpoly's default; "
                "'cv' is least-squares cross-validation.",
            )
    elif bandwidth is not None and (bandwidth <= 0 or not np.isfinite(bandwidth)):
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
    if (
        se_method == "stata"
        and pwidth is not None
        and (not np.isfinite(pwidth) or pwidth <= 0)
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
    elif isinstance(bandwidth, str) and bandwidth.lower() in ("cv", "aicc"):
        from ._bw_cv import lpoly_cv_bandwidth

        bandwidth, _ = lpoly_cv_bandwidth(
            x_data,
            y_data,
            degree,
            kernel,
            bandwidth.lower(),
            _kernel_fn,
            _silverman_bandwidth(x_data),
        )
    elif isinstance(bandwidth, str) and bandwidth.lower() in ("dpi", "dpill"):
        from ._plugin_bw import dpi_regression_bandwidth

        bandwidth = dpi_regression_bandwidth(
            x_data,
            y_data,
            kernel,
            degree,
            reach=4.0 if bandwidth.lower() == "dpill" else np.inf,
        )
    elif isinstance(bandwidth, str):
        bandwidth = _rot_bandwidth(x_data, y_data, degree, kernel)
    if se_method == "stata" and pwidth is None:
        pwidth = 1.5 * _rot_bandwidth(x_data, y_data, degree, kernel)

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
            deriv=int(deriv),
        )

    # Confidence intervals
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lower = fitted - z_crit * se
    ci_upper = fitted + z_crit * se
    if not ci:
        ci_lower = ci_upper = np.full_like(fitted, np.nan)

    result = LPolyResult(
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
        deriv=int(deriv),
        alpha=float(alpha),
    )
    # pilot bandwidth of the Stata standard errors (Stata's r(pwidth))
    result.pwidth = pwidth if se_method == "stata" else None
    return result
