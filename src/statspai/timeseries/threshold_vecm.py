"""Threshold error-correction models (threshold cointegration).

The differences of cointegrated series respond to the lagged equilibrium
error ``w_{t-1} = y1 - b' y2`` with coefficients that depend on the
regime ``w_{t-1}`` is in: two regimes (Hansen and Seo 2002) or three,
with a middle band in which deviations may go uncorrected (Balke and
Fomby 1997). :func:`tvecm_test` is the sup-LM test of Hansen and Seo.
Checked against R ``tsDyn`` (``TVECM``, ``TVECM.HStest``), run as a black
box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _tvecm_core as core
from ._forecast_common import future_index
from ._nlts_common import CoefMixin, check_choice, check_int

__all__ = ["tvecm", "TVECMResult"]

_REGIMES = {1: ["low", "high"], 2: ["low", "middle", "high"]}


@dataclass
class TVECMResult(CoefMixin):
    """Fitted threshold error-correction model returned by :func:`tvecm`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``<equation>:<regime>:ECT``, ``<equation>:<regime>:_cons``,
        ``<equation>:<regime>:LD.<variable>`` ...; coefficients common to
        the regimes carry no regime.
    vcov : pandas.DataFrame
        Takes the thresholds and the cointegrating vector as known.
    coefs : dict of pandas.DataFrame
        By regime: rows the regressors, columns the equations.
    beta : pandas.Series
        ``b`` in ``w = y1 - b' y2``.
    beta_estimated : bool
    thresholds : list of float
        An observation is in the low regime when ``w_{t-1}`` is at most
        the first threshold.
    regime : pandas.Series
        ``'low'``, ``'middle'`` or ``'high'``.
    shares : pandas.Series
        Share of the sample in each regime.
    ect : pandas.Series
        ``w_{t-1}``.
    sigma : pandas.DataFrame
        Error covariance, divisor ``n``.
    ssr, log_likelihood, aic, bic : float
        The penalties count the coefficients, the thresholds, the
        estimated elements of ``beta`` and the error covariance.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros((300, 2))
    >>> for t in range(1, 300):
    ...     w = y[t - 1, 0] - y[t - 1, 1]
    ...     pull = np.array([-0.5, 0.2]) * w * (w < -0.5)
    ...     y[t] = y[t - 1] + pull + rng.normal(size=2)
    >>> fit = sp.tvecm(pd.DataFrame(y, columns=["a", "b"]), beta=1.0)
    >>> isinstance(fit, sp.TVECMResult), sorted(fit.coefs)
    (True, ['high', 'low'])
    """

    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    coefs: Dict[str, pd.DataFrame]
    beta: pd.Series
    beta_estimated: bool
    thresholds: List[float]
    shares: pd.Series
    sigma: pd.DataFrame
    ssr: float
    log_likelihood: float
    aic: float
    bic: float
    lags: int
    trend: str
    regime_terms: str
    var_names: List[str]
    n_obs: int
    n_params: int
    vce: str
    regime: pd.Series = field(repr=False)
    ect: pd.Series = field(repr=False)
    residuals: pd.DataFrame = field(repr=False)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "hansen2002testing",
        "balke1997threshold",
    )

    def _paths(self, start: np.ndarray, shocks: np.ndarray) -> np.ndarray:
        """Levels for ``shocks`` (paths, steps, k) after ``start`` (m, k)."""
        paths, steps, k = shocks.shape
        m = start.shape[0]
        y = np.empty((paths, m + steps, k))
        y[:, :m] = start
        B = np.stack([self.coefs[r].to_numpy(float) for r in self.coefs])
        b = np.concatenate([[1.0], -self.beta.to_numpy(float)])
        th = np.asarray(self.thresholds)
        const = np.ones((paths, 1 if self.trend == "c" else 0))
        for t in range(m, m + steps):
            w = y[:, t - 1] @ b
            lagged = [y[:, t - j] - y[:, t - j - 1] for j in range(1, self.lags + 1)]
            x = np.hstack([w[:, None], const] + lagged)
            reg = np.searchsorted(th, w, side="left")
            y[:, t] = y[:, t - 1] + np.einsum("pi,pik->pk", x, B[reg])
            y[:, t] += shocks[:, t - m]
        return np.asarray(y[:, m:])

    def _draw(self, rng: np.random.Generator, shape: Tuple[int, int]) -> np.ndarray:
        e = self.residuals.to_numpy(float)
        e = e - e.mean(axis=0)
        return np.asarray(e[rng.integers(0, e.shape[0], size=shape)])

    def simulate(self, n: int = 500, seed: Optional[int] = 0) -> pd.DataFrame:
        """``n`` periods of levels from the fitted model, started at the
        first observations and driven by resampled residuals."""
        n = check_int(n, "n", "simulate", 1)
        e = self._draw(np.random.default_rng(seed), (1, n))
        path = self._paths(self._state["levels"][: self.lags + 1], e)[0]
        return pd.DataFrame(path, columns=self.var_names)

    def forecast(
        self,
        horizon: int = 10,
        level: float = 95.0,
        *,
        n_paths: int = 2000,
        seed: Optional[int] = 0,
    ) -> pd.DataFrame:
        """Forecasts of the levels and prediction intervals by simulation.

        Parameters
        ----------
        horizon : int, default 10
        level : float, default 95.0
            Coverage in percent (a value below 1 is read as a share).
        n_paths : int, default 2000
        seed : int, optional

        Returns
        -------
        pandas.DataFrame
            Columns ``(variable, forecast / lower / upper)``: mean and
            quantiles of futures driven by resampled residuals, with the
            estimates taken as known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        pct = float(level) * (100.0 if 0.0 < float(level) < 1.0 else 1.0)
        if not 0.0 < pct < 100.0:
            raise MethodIncompatibility(
                f"forecast: level={level!r} is not a coverage in percent.",
                recovery_hint="Use level=95.",
            )
        Y = self._state["levels"]
        e = self._draw(np.random.default_rng(seed), (n_paths, horizon))
        paths = self._paths(Y[Y.shape[0] - self.lags - 1 :], e)
        a = 0.5 - pct / 200.0
        out = {}
        for i, v in enumerate(self.var_names):
            out[(v, "forecast")] = paths[:, :, i].mean(axis=0)
            out[(v, "lower")] = np.quantile(paths[:, :, i], a, axis=0)
            out[(v, "upper")] = np.quantile(paths[:, :, i], 1.0 - a, axis=0)
        index = future_index(self._state["index"], Y.shape[0], horizon)
        return pd.DataFrame(out, index=index)

    def summary(self) -> str:
        """Cointegrating vector, thresholds and the coefficients."""
        first = self.var_names[0]
        rel = " ".join(f"- {v:.6g} {k}" for k, v in self.beta.items())
        how = "estimated" if self.beta_estimated else "given"
        lines = [
            f"Threshold VECM, {len(self.shares)} regimes, {self.lags} lagged "
            f"differences; n = {self.n_obs}",
            f"equilibrium error: {first} {rel} ({how})",
            "thresholds: " + ", ".join(f"{v:.6g}" for v in self.thresholds),
            "shares: "
            + ", ".join(f"{k} {100 * v:.1f}%" for k, v in self.shares.items()),
            f"log-likelihood {self.log_likelihood:.4f}, AIC {self.aic:.4f}, "
            f"BIC {self.bic:.4f}, SSR {self.ssr:.6g}",
            f"standard errors: {self.vce}, given the thresholds and the vector",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        th = ", ".join(f"{v:.6g}" for v in self.thresholds)
        return (
            f"TVECMResult(thresholds=[{th}], "
            f"beta={[float(f'{v:.6g}') for v in self.beta]}, n_obs={self.n_obs})"
        )


def prepare(
    data: Any, variables: Optional[Sequence[str]], lags: int, trend: str, fn: str
) -> Dict[str, Any]:
    """Checked levels and the pieces of the regression."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a pandas DataFrame.",
            recovery_hint="Pass the series as columns of a DataFrame.",
        )
    check_choice(trend, "trend", fn, ("c", "n"))
    lags = check_int(lags, "lags", fn)
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = [str(v) for v in variables]
    missing = [c for c in names if c not in data.columns]
    if missing or len(set(names)) != len(names) or len(names) < 2:
        raise MethodIncompatibility(
            f"{fn}: variables {names} must be at least two different columns "
            f"of the data{f'; not found: {missing}' if missing else ''}.",
            recovery_hint="Check variables=.",
        )
    from .var import _consecutive_rows

    frame = _consecutive_rows(data[names], fn)
    levels = frame.to_numpy(dtype=float)
    if not np.all(np.isfinite(levels)):
        raise MethodIncompatibility(
            f"{fn}: the series contain infinite values.",
            recovery_hint="Replace or drop them first.",
        )
    k = len(names)
    T, q = levels.shape[0] - 1 - lags, 1 + int(trend == "c") + k * lags
    if T < 2 * (q + k) + 2:
        raise DataInsufficient(
            f"{fn}: {max(T, 0)} observations for {q} coefficients in each "
            "equation and regime.",
            recovery_hint="Use fewer lags or a longer sample.",
        )
    Y, L, Z = core.differences(levels, lags, trend == "c")
    if np.any(np.ptp(Y, axis=0) == 0):
        raise DataInsufficient(
            f"{fn}: a series has constant differences.",
            recovery_hint="Remove it from variables=.",
        )
    return {
        "names": names,
        "lags": lags,
        "levels": levels,
        "index": frame.index,
        "Y": Y,
        "L": L,
        "Z": Z,
        "q": q,
    }


def check_beta(beta: Any, k: int, fn: str) -> Optional[np.ndarray]:
    """``b`` as a vector of ``k - 1`` numbers, or ``None``."""
    if beta is None:
        return None
    try:
        b: np.ndarray = np.atleast_1d(np.asarray(beta, dtype=float)).ravel()
    except (TypeError, ValueError):
        b = np.array([np.nan])
    if b.size != k - 1 or not np.all(np.isfinite(b)):
        raise MethodIncompatibility(
            f"{fn}: beta={beta!r} must hold {k - 1} finite number(s), the "
            "coefficients of the second and later series.",
            recovery_hint="beta=1.0 is the spread y1 - y2 of two series.",
        )
    return np.asarray(b)


def _check_share(trim: Any, fn: str, n_thresholds: int) -> float:
    top = 0.5 if n_thresholds == 1 else 1.0 / 3.0
    ok = np.isscalar(trim) and not isinstance(trim, (str, bool))
    if not ok or not 0.0 < float(trim) < top:
        raise MethodIncompatibility(
            f"{fn}: trim={trim!r} must be a share between 0 and {top:.2g}.",
            recovery_hint="trim=0.1 keeps at least 10% of the sample in "
            "every regime.",
        )
    return float(trim)


@records_call("tvecm")
def tvecm(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: int = 1,
    n_thresholds: int = 1,
    beta: Union[None, float, Sequence[float]] = None,
    threshold: Union[None, float, Sequence[float]] = None,
    regime_terms: str = "all",
    criterion: str = "logdet",
    trend: str = "c",
    trim: float = 0.1,
    n_grid: int = 300,
    n_grid_beta: int = 100,
    vce: str = "robust",
) -> TVECMResult:
    """Threshold vector error-correction model.

    ``dy_t = A_r (w_{t-1}, 1, dy_{t-1}, ..., dy_{t-lags}) + e_t`` with ``r``
    the regime of the equilibrium error ``w_{t-1} = y1 - b' y2``.

    =============================================  ==========================
    Call                                           R ``tsDyn``
    =============================================  ==========================
    ``sp.tvecm(df, beta=1, criterion="ssr")``      ``TVECM(y, lag=1,
                                                   beta=list(exact=1))``
    ``sp.tvecm(df, n_thresholds=2, ...)``          ``TVECM(..., nthresh=2)``
    ``sp.tvecm(df, regime_terms="ect", ...)``      ``common="only_ECT"``
    =============================================  ==========================

    Parameters
    ----------
    data : pandas.DataFrame
        The levels in time order.
    variables : list of str, optional
        At least two series; the first has coefficient one in the
        cointegrating relation. Default every numeric column.
    lags : int, default 1
        Number of lagged differences.
    n_thresholds : {1, 2}, default 1
        Two or three regimes.
    beta : float or sequence of float, optional
        Known ``b``; ``beta=1.0`` makes ``w`` the spread of two series.
        When left out it is estimated: with two series jointly with the
        thresholds, on a grid of six standard errors around the estimate
        of the linear model, and with more series it is that estimate.
    threshold : float or pair, optional
        Known threshold(s) instead of a search.
    regime_terms : {'all', 'ect'}, default 'all'
        Which coefficients differ between the regimes. ``'ect'``: only
        the adjustment to ``w``; with two thresholds the middle regime
        then has none.
    criterion : {'logdet', 'ssr'}, default 'logdet'
        What the search minimises: the log determinant of the error
        covariance (normal likelihood) or the sum of squares over the
        equations.
    trend : {'c', 'n'}, default 'c'
        A constant, or none.
    trim : float, default 0.1
        Smallest share of the sample in a regime.
    n_grid : int, default 300
        Values of a threshold in the first pass. The observed values of
        ``w`` around the best one are all tried in a second pass.
    n_grid_beta : int, default 100
        Values of ``b`` in each of two passes.
    vce : {'robust', 'ols'}, default 'robust'
        Eicker-White without small-sample factor, as in Hansen and Seo,
        or homoskedastic with divisor ``n - k`` for ``k`` coefficients in
        an equation.

    Returns
    -------
    TVECMResult
        Estimates, ``ect``, ``regime``, ``forecast()`` and ``simulate()``.

    Raises
    ------
    MethodIncompatibility
        Unknown columns or options.
    DataInsufficient
        No threshold leaves enough observations in every regime.

    Notes
    -----
    Test the linear model first with :func:`statspai.tvecm_test`. The
    threshold converges faster than the coefficients, so their standard
    errors take it as known; no standard error is given for the
    thresholds. ``sp.tar_test(fit.ect, method="arranged")`` tests for a
    threshold in the equilibrium error alone.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> y = np.zeros((500, 2))
    >>> for t in range(1, 500):
    ...     w = y[t - 1, 0] - y[t - 1, 1]
    ...     pull = np.array([-0.4, 0.2]) * w * (abs(w) > 1.5)
    ...     y[t] = y[t - 1] + pull + rng.normal(size=2)
    >>> df = pd.DataFrame(y, columns=["futures", "spot"])
    >>> fit = sp.tvecm(df, beta=1.0, n_thresholds=2)
    >>> list(fit.shares.index)
    ['low', 'middle', 'high']

    References
    ----------
    [@hansen2002testing], [@balke1997threshold]
    """
    fn = "tvecm"
    check_choice(regime_terms, "regime_terms", fn, ("all", "ect"))
    check_choice(criterion, "criterion", fn, ("logdet", "ssr"))
    check_choice(vce, "vce", fn, ("robust", "ols"))
    if n_thresholds not in (1, 2) or isinstance(n_thresholds, bool):
        raise MethodIncompatibility(
            f"tvecm: n_thresholds must be 1 or 2, got {n_thresholds!r}.",
            recovery_hint="1 threshold gives two regimes, 2 give three.",
        )
    share = _check_share(trim, fn, n_thresholds)
    n_grid = check_int(n_grid, "n_grid", fn, 10)
    n_grid_beta = check_int(n_grid_beta, "n_grid_beta", fn, 5)
    d = prepare(data, variables, lags, trend, fn)
    lags, names = d["lags"], d["names"]
    Y, L, Z, q = d["Y"], d["L"], d["Z"], d["q"]
    T, k = Y.shape
    min_obs = q + k if regime_terms == "all" else 2
    given = check_beta(beta, k, fn)
    fixed = _check_thresholds(threshold, n_thresholds)

    def fit_at(b: np.ndarray, grid: int = n_grid) -> Optional[Dict[str, Any]]:
        s = core.Sorted(Y, L[:, 0] - L[:, 1:] @ b, Z, regime_terms)
        if fixed is None:
            return core.search(s, n_thresholds, share, min_obs, grid, criterion)
        cuts = np.searchsorted(s.w, fixed, side="right")
        sizes = np.diff(np.concatenate([[0], cuts, [T]]))
        if sizes.min() < min_obs:
            return None
        i, j = cuts[:1], cuts[-1:]
        return {
            "cuts": cuts.tolist(),
            "value": float(s.criterion(s.residual(i, j), criterion)[0]),
        }

    estimated = given is None
    if given is not None:
        b = given
        best = fit_at(b)
    else:
        b, se = core.linear_beta(Y, L, Z)
        best = fit_at(b)
        if k == 2:
            half = 6.0 * float(se[0])
            # pairs of thresholds are many: a coarse grid while b moves
            coarse = n_grid if n_thresholds == 1 else min(n_grid, 30)
            for _ in range(2):  # the second pass between the neighbours
                grid = np.linspace(b[0] - half, b[0] + half, n_grid_beta)
                for g in grid:
                    trial = fit_at(np.array([g]), coarse)
                    if trial and (best is None or trial["value"] < best["value"]):
                        best, b = trial, np.array([g])
                half = float(grid[1] - grid[0])
            best = fit_at(b)
    if best is None:
        raise DataInsufficient(
            "tvecm: no threshold leaves enough observations in every regime.",
            recovery_hint="Use fewer lags, regime_terms='ect' or one threshold.",
        )
    w = L[:, 0] - L[:, 1:] @ b
    th = (
        [float(v) for v in fixed]
        if fixed is not None
        else [float(np.sort(w)[c - 1]) for c in best["cuts"]]
    )
    code = np.searchsorted(np.asarray(th), w, side="left")
    labels = _REGIMES[n_thresholds]
    base = ["ECT"] + core.difference_names(names, lags, trend == "c")
    full = np.column_stack([w, Z])
    if regime_terms == "all":
        X = np.hstack([full * (code == r)[:, None] for r in range(len(labels))])
        cols = [f"{r}:{c}" for r in labels for c in base]
    else:
        ends = [0, n_thresholds]
        X = np.hstack([np.column_stack([w * (code == r) for r in ends]), Z])
        cols = [f"{labels[r]}:ECT" for r in ends] + base[1:]
    B, E = core.ols(X, Y)
    S = E.T @ E / T
    V = _coef_vcov(X, E, vce)
    plabels = [f"{v}:{c}" for v in names for c in cols]
    coefs = {}
    for r, lab in enumerate(labels):
        if regime_terms == "all":
            block = B[r * q : (r + 1) * q]
        else:
            row = {0: 0, n_thresholds: 1}.get(r)
            ect = B[[row]] if row is not None else np.zeros((1, k))
            block = np.vstack([ect, B[2:]])
        coefs[lab] = pd.DataFrame(block, index=base, columns=names)
    ll = -0.5 * T * (k * (1.0 + np.log(2.0 * np.pi)) + np.linalg.slogdet(S)[1])
    n_par = (
        B.size
        + (0 if fixed is not None else n_thresholds)
        + (k - 1 if estimated else 0)
        + k * (k + 1) // 2
    )
    index = d["index"][lags + 1 :]
    reg = pd.Series(np.asarray(labels, dtype=object)[code], index=index)
    return TVECMResult(
        params=pd.Series(B.T.ravel(), index=plabels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=plabels),
        vcov=pd.DataFrame(V, index=plabels, columns=plabels),
        coefs=coefs,
        beta=pd.Series(b, index=names[1:]),
        beta_estimated=estimated,
        thresholds=th,
        shares=pd.Series(
            [float(np.mean(code == r)) for r in range(len(labels))], index=labels
        ),
        sigma=pd.DataFrame(S, index=names, columns=names),
        ssr=float(np.sum(E * E)),
        log_likelihood=float(ll),
        aic=float(-2.0 * ll + 2.0 * n_par),
        bic=float(-2.0 * ll + np.log(T) * n_par),
        lags=lags,
        trend=trend,
        regime_terms=regime_terms,
        var_names=names,
        n_obs=int(T),
        n_params=int(n_par),
        vce=vce,
        regime=reg,
        ect=pd.Series(w, index=index),
        residuals=pd.DataFrame(E, index=index, columns=names),
        _state={"levels": d["levels"], "index": d["index"]},
    )


def _check_thresholds(threshold: Any, n_thresholds: int) -> Optional[np.ndarray]:
    if threshold is None:
        return None
    try:
        th: np.ndarray = np.atleast_1d(np.asarray(threshold, dtype=float)).ravel()
    except (TypeError, ValueError):
        th = np.array([np.nan])
    if (
        th.size != n_thresholds
        or not np.all(np.isfinite(th))
        or np.any(np.diff(th) <= 0)
    ):
        raise MethodIncompatibility(
            f"tvecm: threshold={threshold!r} must hold {n_thresholds} increasing "
            "number(s).",
            recovery_hint="Set n_thresholds= to the number of thresholds given.",
        )
    return np.asarray(th)


def _coef_vcov(X: np.ndarray, E: np.ndarray, vce: str) -> np.ndarray:
    """Covariance of ``vec(B)``, equation by equation."""
    T, q = X.shape
    k = E.shape[1]
    R = np.linalg.qr(X, mode="r")
    Ri = np.linalg.inv(R)
    bread = Ri @ Ri.T
    if vce == "ols":
        return np.asarray(np.kron(E.T @ E / (T - q), bread))
    sc = np.einsum("ti,tj->tij", E, X @ bread).reshape(T, k * q)
    return np.asarray(sc.T @ sc)
