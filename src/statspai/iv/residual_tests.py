"""Residual-based specification tests after IV: heteroskedasticity
(Pagan-Hall, ``ivhettest``) and serial correlation (Cumby-Huizinga,
``actest`` / ``ivactest``).

Both work on the residuals and design of a fitted ``sp.iv`` / ``sp.ivreg``
2SLS or two-step GMM result (see :mod:`statspai.iv.spec_tests` for the
shared plumbing). After GMM the residuals are the GMM ones, as ``ivhettest``
and ``actest`` use after ``ivreg2 ..., gmm2s``.

References
----------
Baum, C.F., Schaffer, M.E. and Stillman, S. (2007). [@baum2007enhanced]

White, H. (1980). [@white1980heteroskedasticity]

Breusch, T.S. and Pagan, A.R. (1979). [@breusch1979simple]

Godfrey, L.G. (1978). [@godfrey1978testing]
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._dict_result import DictResult
from ..core._call_record import records_call
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, MethodIncompatibility
from .spec_tests import _design, _resolve_vce, _sample_column, _tsls

__all__ = [
    "pagan_hall",
    "cumby_huizinga",
    "PaganHallResult",
    "CumbyHuizingaResult",
]


class PaganHallResult(DictResult):
    """Result of :func:`pagan_hall` (a ``dict`` with the result protocol).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=(500, 3))
    >>> u = rng.normal(size=500)
    >>> d = z @ np.array([1.0, 0.6, 0.4]) + 0.5 * u + rng.normal(size=500)
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d, "z1": z[:, 0],
    ...                    "z2": z[:, 1], "z3": z[:, 2]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2 + z3)", data=df)
    >>> out = sp.pagan_hall(fit)
    >>> isinstance(out, sp.PaganHallResult)
    True
    """

    _title = "Pagan-Hall heteroskedasticity test after IV"
    _citation_keys = ("pagan1983diagnostic", "baum2007enhanced")


class CumbyHuizingaResult(DictResult):
    """Result of :func:`cumby_huizinga` (a ``dict`` with the result protocol).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=(500, 3))
    >>> u = rng.normal(size=500)
    >>> d = z @ np.array([1.0, 0.6, 0.4]) + 0.5 * u + rng.normal(size=500)
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d, "z1": z[:, 0],
    ...                    "z2": z[:, 1], "z3": z[:, 2]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2 + z3)", data=df)
    >>> out = sp.cumby_huizinga(fit, q=0, s=2)
    >>> isinstance(out, sp.CumbyHuizingaResult), out["lags"]
    (True, [1, 2])
    """

    _title = "Cumby-Huizinga test for serial correlation after IV"
    _citation_keys = ("cumby1992testing", "baum2007enhanced")


# ----------------------------------------------------------------------
#  Pagan-Hall
# ----------------------------------------------------------------------

_INDICATOR_SETS = ("ivlev", "ivsq", "ivcp", "fitlev", "fitsq")


def _residual_design(result: Any, what: str) -> Dict[str, Any]:
    """Design, coefficients and residuals of a 2SLS or two-step GMM fit.

    A 2SLS fit (``data_info['iv']``) is validated by
    :func:`statspai.iv.spec_tests._design`; a GMM fit carries its design in
    ``data_info['iv_gmm']`` with the estimated coefficients and the
    second-step weight matrix. ``X_hat`` is the projection of the
    regressors on the instruments in both cases (``ivhettest``'s Xhat).
    """
    di = getattr(result, "data_info", None) or {}
    mi = getattr(result, "model_info", None) or {}
    gmm = di.get("iv_gmm")
    if di.get("iv") is None and isinstance(gmm, dict):
        if gmm.get("weighted"):
            raise MethodIncompatibility(
                f"{what} is not implemented for weighted IV fits.",
                recovery_hint="Refit without weights=.",
            )
        if mi.get("absorb"):
            raise MethodIncompatibility(
                f"{what} is not defined here for fits with absorbed fixed "
                "effects: the stored design is the within-transformed one.",
                recovery_hint="Put the fixed effects in the formula as "
                "dummies (C(id)) if the test is needed.",
                diagnostics={"absorb": mi.get("absorb")},
            )
        y = np.asarray(gmm["y"], dtype=float)
        X = np.asarray(gmm["X"], dtype=float)
        W = np.asarray(gmm["W"], dtype=float)
        beta = np.asarray(gmm["params"], dtype=float)
        Q, _ = np.linalg.qr(W)
        return {
            "y": y,
            "X": X,
            "W": W,
            "beta": beta,
            "u": y - X @ beta,
            "X_hat": Q @ (Q.T @ X),
            "estimator": "gmm",
            "weight": np.asarray(gmm["weight_matrix"], dtype=float),
        }
    des = _design(result, what, allow_absorb=False)
    beta, u, X_hat = _tsls(des["y"], des["X"], des["W"])
    return {
        "y": des["y"],
        "X": des["X"],
        "W": des["W"],
        "beta": beta,
        "u": u,
        "X_hat": X_hat,
        "estimator": "2sls",
        "weight": None,
    }


def _independent_columns(P: np.ndarray) -> np.ndarray:
    """Drop centred indicator columns that are linear combinations of others
    (squares of dummies, duplicates), keeping the first of each set."""
    Pc = P - P.mean(axis=0)
    keep: List[int] = []
    scale = max(float(np.abs(Pc).max()), 1.0)
    for j in range(Pc.shape[1]):
        trial = Pc[:, keep + [j]]
        sing = np.linalg.svd(trial, compute_uv=False)
        if sing.min() > 1e-9 * scale * np.sqrt(len(Pc)):
            keep.append(j)
    return P[:, keep]


def pagan_hall(
    result: Any,
    indicators: Union[str, Sequence[str], np.ndarray, pd.DataFrame] = "ivlev",
    *,
    data: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
) -> PaganHallResult:
    r"""Pagan-Hall test of heteroskedasticity after IV (``ivhettest``).

    Tests ``H0: E[u^2 | psi] = sigma^2`` for indicator variables ``psi``
    without requiring the rest of the system (the reduced forms of the
    endogenous regressors) to be homoskedastic. With
    ``D = n^{-1} sum psi_i (u_i^2 - sigma^2)``,
    ``Gamma = n^{-1} sum (psi_i - psi_bar)' X_i u_i``, ``mu_3``, ``mu_4``
    the third and fourth moments of the residuals and
    ``X_hat = P_Z X``, the statistic is ``n D' B^{-1} D`` with

    .. math::

        B = (\mu_4 - \sigma^4) \tfrac1n \tilde\Psi'\tilde\Psi
            - 2\mu_3 \tfrac1n \tilde\Psi'\hat X (\tfrac1n \hat X'\hat X)^{-1}
              \Gamma' - (\cdot)' + 4\sigma^2 \Gamma
              (\tfrac1n \hat X'\hat X)^{-1}\Gamma',

    ``Psi~`` the centred indicators, chi-squared with ``p`` (number of
    indicators) degrees of freedom. Three special cases are returned with
    it, as ``ivhettest, all`` prints them: assuming normal errors
    (``mu_3 = 0``, ``mu_4 = 3 sigma^4``), assuming the rest of the system
    homoskedastic (White / Koenker ``n R^2``), and both
    (Breusch-Pagan / Godfrey / Cook-Weisberg).

    Parameters
    ----------
    result : EconometricResults
        A 2SLS fit from ``sp.iv`` / ``sp.ivreg`` (``method='2sls'``) or a
        two-step GMM fit (``sp.iv(..., method='gmm')``), without absorbed
        fixed effects or weights. The covariance type of the fit does not
        matter: the test uses the residuals of the fitted coefficients
        (the GMM ones after GMM, as ``ivhettest`` after ``ivreg2 ...,
        gmm2s``), and ``X_hat`` is the first-stage projection of the
        regressors in both cases.
    indicators : str, list of str, array or DataFrame, default 'ivlev'
        ``'ivlev'`` levels of all instruments (included and excluded, not
        the constant); ``'ivsq'`` levels and squares; ``'ivcp'`` levels,
        squares and cross-products; ``'fitlev'`` the IV fitted value
        ``X_hat b`` (``b`` the fitted coefficients); ``'fitsq'`` that value
        and its square. A list of
        column names (read from ``data`` on the estimation sample) or an
        ``(n, p)`` array gives a custom set. Indicator columns that are
        linearly dependent after centring are dropped (``df`` reports the
        number used).
    data : DataFrame, optional
        Needed only when ``indicators`` names columns.
    alpha : float, default 0.05
        Level used for the ``reject`` flag.

    Returns
    -------
    PaganHallResult
        ``statistic`` / ``pvalue`` (Pagan-Hall general), ``df``,
        ``ph_normal`` / ``ph_normal_pvalue``, ``white_koenker`` /
        ``white_koenker_pvalue``, ``breusch_pagan`` /
        ``breusch_pagan_pvalue``, ``indicators``, ``reject``.

    Raises
    ------
    MethodIncompatibility
        Unknown indicator set, a fit that is neither 2SLS nor two-step GMM
        (LIML / Fuller / JIVE), absorbed fixed effects or weights.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> n = 400
    >>> z = rng.normal(size=(n, 2))
    >>> u = rng.normal(size=n) * (1 + np.abs(z[:, 0]))
    >>> d = z.sum(axis=1) + 0.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d,
    ...                    "z1": z[:, 0], "z2": z[:, 1]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2)", data=df)
    >>> out = sp.pagan_hall(fit, indicators="ivsq")
    >>> out["df"]
    4

    References
    ----------
    Pagan, A.R. and Hall, A.D. (1983). [@pagan1983diagnostic]

    Baum, C.F., Schaffer, M.E. and Stillman, S. (2007). [@baum2007enhanced]

    White, H. (1980). [@white1980heteroskedasticity]

    Breusch, T.S. and Pagan, A.R. (1979). [@breusch1979simple]
    """
    what = "sp.pagan_hall"
    des = _residual_design(result, what)
    y, X, W = des["y"], des["X"], des["W"]
    n = len(y)
    beta, u, X_hat = des["beta"], des["u"], des["X_hat"]
    levels = W[:, [j for j in range(W.shape[1]) if np.ptp(W[:, j]) > 0.0]]
    if isinstance(indicators, str):
        key = indicators.lower()
        if key == "ivlev":
            Psi = levels
        elif key == "ivsq":
            Psi = np.column_stack([levels, levels**2])
        elif key == "ivcp":
            pairs = combinations_with_replacement(range(levels.shape[1]), 2)
            cross = [levels[:, a] * levels[:, b] for a, b in pairs]
            Psi = np.column_stack([levels] + cross)
        elif key in ("fitlev", "fitsq"):
            fit = X_hat @ beta
            Psi = fit[:, None] if key == "fitlev" else np.column_stack([fit, fit**2])
        else:
            raise MethodIncompatibility(
                f"{what}: indicators={indicators!r} is not one of "
                f"{list(_INDICATOR_SETS)}, a list of columns or an array.",
                recovery_hint="Use 'ivlev' (ivhettest's default) or pass the "
                "indicator variables.",
            )
        label = key
    elif isinstance(indicators, pd.DataFrame) or (
        isinstance(indicators, np.ndarray) and indicators.ndim == 2
    ):
        Psi = np.asarray(indicators, dtype=float)
        if Psi.shape[0] != n:
            raise MethodIncompatibility(
                f"{what}: indicators has {Psi.shape[0]} rows; the estimation "
                f"sample has {n}.",
                recovery_hint="Align the indicators with the estimation sample.",
            )
        label = "custom"
    else:
        names = list(indicators)
        Psi = np.column_stack(
            [
                np.asarray(_sample_column(nm, data, result, n, "indicators"), float)
                for nm in names
            ]
        )
        label = "custom: " + " ".join(map(str, names))
    if not np.all(np.isfinite(Psi)):
        raise DataInsufficient(
            f"{what}: the indicator variables contain missing or infinite values.",
            recovery_hint="Pass indicators observed on the whole estimation sample.",
        )
    Psi = _independent_columns(Psi)
    p = Psi.shape[1]
    if p == 0:
        raise MethodIncompatibility(
            f"{what}: no indicator variable varies over the sample.",
            recovery_hint="Pass indicators that vary.",
        )
    Pc = Psi - Psi.mean(axis=0)
    s2 = float(u @ u / n)
    mu3 = float(np.mean(u**3))
    mu4 = float(np.mean(u**4))
    D = Psi.T @ (u**2 - s2) / n
    Gamma = (Pc * u[:, None]).T @ X / n
    Q_inv = np.linalg.inv(X_hat.T @ X_hat / n)
    PP = Pc.T @ Pc / n
    B2 = -2.0 * mu3 * (Pc.T @ X_hat / n) @ Q_inv @ Gamma.T
    B4 = 4.0 * s2 * Gamma @ Q_inv @ Gamma.T

    def quad(B: np.ndarray) -> float:
        return float(n * D @ np.linalg.solve(B, D))

    general = quad((mu4 - s2**2) * PP + B2 + B2.T + B4)
    normal = quad(2.0 * s2**2 * PP + B4)
    koenker = quad((mu4 - s2**2) * PP)
    bp = quad(2.0 * s2**2 * PP)
    pval = float(stats.chi2.sf(general, p))
    return PaganHallResult(
        {
            "test": "Pagan-Hall general test statistic",
            "H0": "Disturbance is homoskedastic",
            "statistic": general,
            "df": int(p),
            "pvalue": pval,
            "reject": bool(pval < alpha),
            "ph_normal": normal,
            "ph_normal_pvalue": float(stats.chi2.sf(normal, p)),
            "white_koenker": koenker,
            "white_koenker_pvalue": float(stats.chi2.sf(koenker, p)),
            "breusch_pagan": bp,
            "breusch_pagan_pvalue": float(stats.chi2.sf(bp, p)),
            "indicators": label,
            "estimator": des["estimator"],
            "nobs": int(n),
        }
    )


# ----------------------------------------------------------------------
#  Cumby-Huizinga
# ----------------------------------------------------------------------


def _time_order(
    result: Any, time: Any, data: Optional[pd.DataFrame], n: int, what: str
) -> Optional[np.ndarray]:
    """Permutation putting the estimation sample in time order, refusing
    gaps and repeated periods (a lag across a gap is not a lag)."""
    if time is None:
        return None
    t = pd.Series(_sample_column(time, data, result, n, "time"))
    if t.isna().any():
        raise DataInsufficient(
            f"{what}: the time variable has missing values on the sample.",
            recovery_hint="Drop the rows with a missing period.",
        )
    order = np.argsort(t.to_numpy(), kind="stable")
    ts = t.to_numpy()[order]
    steps = np.diff(ts)
    if pd.api.types.is_datetime64_any_dtype(t):
        steps = steps.astype("timedelta64[ns]").astype(np.int64)
    steps = np.asarray(steps, dtype=float)
    if len(steps) and (steps.min() <= 0 or not np.allclose(steps, steps[0])):
        raise MethodIncompatibility(
            f"{what}: the time variable has gaps or repeated periods on the "
            "estimation sample; lagged residuals would cross them.",
            recovery_hint="Use a single, gap-free time series (the test is "
            "for one time series, not a panel).",
            diagnostics={
                "min_step": float(steps.min()),
                "max_step": float(steps.max()),
            },
        )
    return order


#: ``kernel=`` spellings (``actest`` / ``ivreg2`` names and abbreviations)
#: -> the kernel name of :func:`statspai.timeseries.lrvar._kernel_weights`.
_CH_KERNELS = {
    "bartlett": "bartlett",
    "bar": "bartlett",
    "newey-west": "bartlett",
    "parzen": "parzen",
    "par": "parzen",
    "truncated": "truncated",
    "tru": "truncated",
    "tukey-hanning": "tukey-hanning",
    "thann": "tukey-hanning",
    "quadratic spectral": "qs",
    "quadratic-spectral": "qs",
    "quadraticspectral": "qs",
    "qs": "qs",
}


def _ch_kernel_weights(
    kernel: Optional[str], bw: Any, q: int, T: int, what: str
) -> Tuple[np.ndarray, str, Optional[float]]:
    """Weights ``w_1, w_2, ...`` of the lagged cross-products in ``Psi``.

    Without ``kernel`` the truncated kernel with ``q`` lags (``actest``'s
    default). With it, ``w_j = k(j / bw)`` in ``ivreg2``'s convention:
    the Bartlett weights are ``1 - j / bw``, so ``bw = lags + 1``; the
    quadratic-spectral kernel uses every lag.
    """
    if kernel is None and bw is None:
        return np.ones(q), "truncated (default, bw = q)", None
    if kernel is None or bw is None:
        raise MethodIncompatibility(
            f"{what}: kernel= and bw= go together (actest's kernel() and bw()).",
            recovery_hint="Pass both, e.g. kernel='bartlett', bw=4, or neither.",
        )
    key = _CH_KERNELS.get(str(kernel).strip().lower())
    if key is None:
        raise MethodIncompatibility(
            f"{what}: kernel={kernel!r} is not implemented.",
            recovery_hint="Use 'bartlett', 'parzen', 'truncated', "
            "'tukey-hanning' or 'quadratic-spectral'.",
            diagnostics={"kernel": kernel, "valid": sorted(set(_CH_KERNELS.values()))},
        )
    numeric = (int, float, np.integer, np.floating)
    if isinstance(bw, bool) or not isinstance(bw, numeric):
        raise MethodIncompatibility(
            f"{what}: bw must be a positive number; got {bw!r}.",
            recovery_hint="Pass e.g. bw=4 (ivreg2's bandwidth, lags + 1 for "
            "the Bartlett kernel).",
        )
    bw_f = float(bw)
    if not np.isfinite(bw_f) or bw_f <= 0:
        raise MethodIncompatibility(
            f"{what}: bw must be a positive number; got {bw!r}.",
            recovery_hint="Pass e.g. bw=4.",
        )
    if bw_f > T - 1:
        raise MethodIncompatibility(
            f"{what}: bw={bw!r} exceeds the time span of the sample ({T} " "periods).",
            recovery_hint="Use a smaller bandwidth.",
            diagnostics={"bw": bw_f, "nobs": T},
        )
    from ..timeseries.lrvar import _kernel_weights

    j = np.arange(1, T)
    weights = _kernel_weights(j / bw_f, key)
    if key != "qs":
        last = int(np.flatnonzero(weights)[-1]) + 1 if weights.any() else 0
        weights = weights[:last]
    return np.asarray(weights, dtype=float), key, bw_f


@records_call("cumby_huizinga")
def cumby_huizinga(
    result: Any,
    q: int = 0,
    s: int = 1,
    *,
    vce: Optional[str] = None,
    time: Any = None,
    data: Optional[pd.DataFrame] = None,
    d_weight: str = "estimator",
    kernel: Optional[str] = None,
    bw: Optional[float] = None,
    alpha: float = 0.05,
) -> CumbyHuizingaResult:
    """Cumby-Huizinga test for serial correlation of the IV errors.

    Tests that the residual autocorrelations at lags ``q+1, ..., q+s`` are
    zero under the null that the error is a moving average of order ``q``
    (``q = 0``: no serial correlation). The statistic is
    ``T r' V^{-1} r`` with ``r`` the sample autocorrelations of the
    residuals (lagged residuals set to zero before the start of the
    sample) and ``V`` their asymptotic covariance, which accounts for the
    estimation of the coefficients through the estimator's influence
    function. The long-run covariance ``Psi`` of
    ``(u_t Z_t, u_t u_{t-q-1}, ...)`` uses by default the truncated kernel
    with ``q`` lags, the natural choice under an MA(q) null; ``kernel=``
    with ``bw=`` replaces it by a kernel-weighted (HAC under
    ``vce='robust'``, AC under ``vce='iid'``) estimate, ``actest, ...
    kernel() bw()``. Under ``vce='iid'`` with ``q = 0`` and no kernel this
    is the Breusch-Godfrey / Sargan statistic. A ``Psi`` that is not
    positive semi-definite has its negative eigenvalues replaced by their
    absolute values, as ``actest`` does (``psd_adjusted``).

    Parameters
    ----------
    result : EconometricResults
        A 2SLS fit from ``sp.iv`` / ``sp.ivreg``, or a two-step GMM fit
        (``method='gmm'``, whose residuals are then used, as ``actest``
        after ``ivreg2 ..., gmm2s``), on one time series (no absorbed fixed
        effects).
    q : int, default 0
        Order of the moving average under the null; the lowest lag tested
        is ``q + 1``.
    s : int, default 1
        Number of lags tested (``q+1 .. q+s``); the statistic is
        chi-squared with ``s`` degrees of freedom.
    vce : {'iid', 'robust'}, optional
        Conditional homoskedasticity or heteroskedasticity-robust. Default:
        ``'robust'`` if the fit used a robust covariance, else ``'iid'``.
        Cluster-robust fits are refused, as by ``ivactest``.
    time : str or array-like, optional
        Time variable (a column of ``data`` or an array aligned with the
        estimation sample). The rows are put in time order and gaps are
        refused. Without it, the estimation-sample row order is taken to
        be consecutive periods.
    data : DataFrame, optional
        Needed only when ``time`` is a column name.
    d_weight : {'estimator', 'efficient'}, default 'estimator'
        Weight matrix in the coefficient influence function. ``'estimator'``
        uses the weight of the estimator that produced the residuals:
        ``(Z'Z)^{-1}`` after 2SLS, the second-step weight matrix after GMM.
        ``'efficient'`` uses the inverse of the estimated
        long-run covariance of ``Z u``, the influence function of efficient
        two-step GMM; this is what Stata's ``actest`` computes after any
        IV fit, and reproduces it. The two coincide under ``vce='iid'``
        with ``q = 0``.
    kernel : {'bartlett', 'parzen', 'truncated', 'tukey-hanning', \
'quadratic-spectral'}, optional
        Kernel of the long-run covariance ``Psi`` (``actest``'s
        ``kernel()``; ivreg2's abbreviations such as ``'bar'`` are
        accepted). Needs ``bw``. The lag-``j`` cross-products get weight
        ``k(j / bw)``. Without it, the truncated kernel with ``q`` lags.
    bw : float, optional
        Bandwidth in ivreg2's convention (``actest``'s ``bw()``): the
        Bartlett weights are ``1 - j / bw``, so ``bw = 4`` uses three lags
        (Newey-West with ``bw - 1`` lags). A positive number (real values
        are accepted, as by ``actest``), at most ``T - 1``. Needs
        ``kernel``.
    alpha : float, default 0.05
        Level used for the ``reject`` flag.

    Returns
    -------
    CumbyHuizingaResult
        ``statistic``, ``df`` (= ``s``), ``pvalue``, ``reject``,
        ``lags`` (tested lag orders), ``autocorrelations``, ``q``,
        ``vce``, ``kernel``, ``bw``, ``psd_adjusted``, ``time_order``,
        ``estimator``.

    Raises
    ------
    MethodIncompatibility
        ``q`` / ``s`` invalid, a cluster-robust request, gaps in ``time``,
        ``kernel`` / ``bw`` invalid or given alone, or a fit that is
        neither 2SLS nor two-step GMM.
    DataInsufficient
        Fewer observations than ``q + s + 2``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> n = 300
    >>> z = rng.normal(size=(n, 2))
    >>> e = rng.normal(size=n)
    >>> u = e + 0.6 * np.r_[0.0, e[:-1]]  # MA(1)
    >>> d = z.sum(axis=1) + 0.5 * u + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1 + 2 * d + u, "d": d,
    ...                    "z1": z[:, 0], "z2": z[:, 1]})
    >>> fit = sp.ivreg("y ~ (d ~ z1 + z2)", data=df, robust="hc1")
    >>> out = sp.cumby_huizinga(fit, q=1, s=2)
    >>> out["lags"]
    [2, 3]

    References
    ----------
    Cumby, R.E. and Huizinga, J. (1992). [@cumby1992testing]

    Baum, C.F., Schaffer, M.E. and Stillman, S. (2007). [@baum2007enhanced]

    Godfrey, L.G. (1978). [@godfrey1978testing]
    """
    what = "sp.cumby_huizinga"
    for name, value, low in (("q", q, 0), ("s", s, 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise MethodIncompatibility(
                f"{what}: {name} must be an integer; got {value!r}.",
                recovery_hint="q >= 0 is the MA order under H0, s >= 1 the "
                "number of lags tested.",
            )
        if value < low:
            raise MethodIncompatibility(
                f"{what}: {name} = {value} but must be >= {low}.",
                recovery_hint="q >= 0 is the MA order under H0, s >= 1 the "
                "number of lags tested.",
                diagnostics={name: int(value)},
            )
    q, s = int(q), int(s)
    if d_weight not in ("estimator", "efficient"):
        raise MethodIncompatibility(
            f"{what}: d_weight={d_weight!r} is not 'estimator' or 'efficient'.",
            recovery_hint="'estimator' for the 2SLS influence function, "
            "'efficient' to reproduce Stata's actest.",
        )
    des = _residual_design(result, what)
    y, X, Z = des["y"], des["X"], des["W"]
    T = len(y)
    if vce is not None and str(vce).lower() == "cluster":
        kind = "cluster"
    else:
        kind, _ = (
            _resolve_vce(result, vce, None, None, T, what)
            if (
                vce is not None
                or not (getattr(result, "model_info", {}) or {}).get("cluster")
            )
            else ("cluster", None)
        )
    if kind == "cluster":
        raise MethodIncompatibility(
            f"{what}: the test is for a single time series and is not "
            "defined for a cluster-robust covariance.",
            recovery_hint="Pass vce='robust' (heteroskedasticity) or " "vce='iid'.",
        )
    if T < q + s + 2:
        raise DataInsufficient(
            f"{what}: {T} observations cannot identify autocorrelations up "
            f"to lag {q + s}.",
            recovery_hint="Lower q or s.",
            diagnostics={"nobs": T, "max_lag": q + s},
        )
    lag_w, kernel_name, bw_used = _ch_kernel_weights(kernel, bw, q, T, what)
    order = _time_order(result, time, data, T, what)
    u = des["u"]
    if order is not None:
        u, X, Z = u[order], X[order], Z[order]
    s2 = float(u @ u / T)
    E = np.zeros((T, s))
    for j in range(s):
        lag = q + 1 + j
        E[lag:, j] = u[:-lag]
    # actest's autocorrelations: the slope of the lagged residual on the
    # residual, with an intercept when the model has one. 2SLS residuals
    # have mean zero, so this is (E'u / T) / s2; over-identified GMM
    # residuals need not, and the regression then demeans both.
    has_const = bool(
        np.any(np.all(np.abs(X - X[:1]) <= 1e-12 * np.abs(X[:1]).clip(1.0), axis=0))
    )
    if has_const:
        uc = u - u.mean()
        r = ((E - E.mean(axis=0)).T @ uc) / float(uc @ uc)
    else:
        r = (E.T @ u) / float(u @ u)
    B = -(E.T @ X / T) / s2
    A = np.column_stack([Z, E])
    if kind == "iid":
        Psi = s2 * (A.T @ A) / T
        for lag, w in enumerate(lag_w, start=1):
            if w == 0.0 or lag >= T:
                continue
            R = A[lag:].T @ A[:-lag] / T
            Psi += w * float(u[lag:] @ u[:-lag] / T) * (R + R.T)
    else:
        eta = A * u[:, None]
        Psi = eta.T @ eta / T
        for lag, w in enumerate(lag_w, start=1):
            if w == 0.0 or lag >= T:
                continue
            R = eta[lag:].T @ eta[:-lag] / T
            Psi += w * (R + R.T)
    # A Psi that is not positive semi-definite (truncated / Tukey-Hanning
    # kernel) has its negative eigenvalues replaced by their absolute
    # values (Stock-Watson 2008), as actest does to Psi itself.
    Psi = (Psi + Psi.T) / 2.0
    evals, evecs = np.linalg.eigh(Psi)
    psd_adjusted = bool(evals.min() < -1e-12 * max(float(np.abs(evals).max()), 1e-300))
    if psd_adjusted:
        Psi = (evecs * np.abs(evals)) @ evecs.T
    h = Z.shape[1]
    if d_weight == "efficient":
        weight = _pinv(Psi[:h, :h])
    elif des["weight"] is not None:
        weight = des["weight"]
    else:
        weight = np.linalg.inv(Z.T @ Z / T)
    XZ = X.T @ Z / T
    D = np.linalg.solve(XZ @ weight @ XZ.T, XZ @ weight)
    Phi = np.hstack([B @ D, np.eye(s) / s2])
    V = Phi @ Psi @ Phi.T
    V = (V + V.T) / 2.0
    stat = float(T * r @ np.linalg.solve(V, r))
    pval = float(stats.chi2.sf(stat, s))
    lags = list(range(q + 1, q + s + 1))
    return CumbyHuizingaResult(
        {
            "test": "Cumby-Huizinga test",
            "H0": (
                "errors nonautocorrelated"
                if q == 0
                else f"errors are MA({q}); no autocorrelation at lags {lags}"
            ),
            "statistic": stat,
            "df": int(s),
            "pvalue": pval,
            "reject": bool(pval < alpha),
            "lags": lags,
            "q": int(q),
            "autocorrelations": [float(v) for v in r],
            "vce": "i.i.d." if kind == "iid" else "heteroskedasticity-robust",
            "kernel": kernel_name,
            "bw": bw_used,
            "d_weight": d_weight,
            "estimator": des["estimator"],
            "psd_adjusted": psd_adjusted,
            "time_order": "time variable" if order is not None else "row order",
            "nobs": int(T),
        }
    )
