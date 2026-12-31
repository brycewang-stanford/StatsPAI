"""Random-coefficient autoregression and the CHARMA volatility model.

Both are normal models whose conditional variance is a quadratic form:
``h_t = sigma2 + u_t' Omega u_t`` with ``u_t`` the lagged values of the
series (random-coefficient autoregression, Nicholls and Quinn 1982) or
the lagged errors (CHARMA, Tsay 1987). Checked against Stata ``mlexp`` with the same
likelihood written out.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize

from .._deferred import stats
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from . import _smooth_derivs as _sd
from ._forecast_common import (
    Levels,
    forecast_frame,
    future_index,
    normalise_levels,
    path_quantiles,
    read_series,
)
from ._nlts_common import CoefMixin, check_choice, check_int, likelihood_vcov

__all__ = ["rcar", "charma", "RandomCoefficientResult"]


class _Likelihood:
    """Conditional normal likelihood in ``(b, sigma2, omega)``.

    ``X`` the mean regressors; ``U(b)`` the variables of the quadratic
    form: fixed (lags of the series) or the lagged errors.
    """

    def __init__(
        self,
        y: np.ndarray,
        ar: Sequence[int],
        order: Sequence[int],
        constant: bool,
        errors: bool,
        diagonal: bool,
    ) -> None:
        p = max(ar) if len(ar) else 0
        n = y.size
        self.errors = errors
        self.order = list(order)
        m = max(order)
        cols: List[np.ndarray] = [np.ones(n - p)] if constant else []
        cols += [y[p - j : n - j] for j in ar]
        Xall = np.column_stack(cols) if cols else np.empty((n - p, 0))
        self.start = p + m if errors else max(p, m)
        drop = self.start - p
        self.y, self.X = y[self.start :], Xall[drop:]
        if errors:
            self.yl = np.column_stack([y[self.start - j : n - j] for j in order])
            self.Xl = np.stack(
                [Xall[drop - j : Xall.shape[0] - j] for j in order], axis=1
            )
            self.U0 = None
        else:
            self.U0 = np.column_stack([y[self.start - j : n - j] for j in order])
        self.k, self.m = self.X.shape[1], len(order)
        i, j = np.tril_indices(self.m)
        if diagonal:
            i = j = np.arange(self.m)
        self.i, self.j = i, j
        self.mult = np.where(i == j, 1.0, 2.0)

    def U(self, b: np.ndarray) -> np.ndarray:
        if self.U0 is not None:
            return self.U0
        return np.asarray(self.yl - self.Xl @ b)

    def omega(self, v: np.ndarray) -> np.ndarray:
        Om = np.zeros((self.m, self.m))
        Om[self.i, self.j] = v
        Om[self.j, self.i] = v
        return Om

    def parts(self, b: np.ndarray, s2: float, v: np.ndarray) -> Tuple[np.ndarray, ...]:
        e = self.y - self.X @ b
        U = self.U(b)
        Q = U[:, self.i] * U[:, self.j] * self.mult
        return e, s2 + Q @ v, U, Q

    def terms(self, theta: np.ndarray) -> np.ndarray:
        k = self.k
        e, h, _, _ = self.parts(theta[:k], float(theta[k]), theta[k + 1 :])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(-0.5 * (np.log(2.0 * np.pi) + np.log(h) + e * e / h))

    def free(self, r: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Natural parameters from ``(b, log sigma2, factor)``, with ``L``."""
        k = self.k
        L = np.zeros((self.m, self.m))
        L[self.i, self.j] = r[k + 1 :]
        Om = L @ L.T
        return r[:k], float(np.exp(np.clip(r[k], -60, 60))), Om[self.i, self.j], L

    def objective(self, r: np.ndarray) -> Tuple[float, np.ndarray]:
        """Minus the mean log-likelihood and its gradient."""
        b, s2, v, L = self.free(r)
        e, h, U, _ = self.parts(b, s2, v)
        n = e.size
        val = 0.5 * float(np.mean(np.log(2.0 * np.pi) + np.log(h) + e * e / h))
        dh = 0.5 * (1.0 / h - e * e / (h * h))  # d(-l)/dh
        gb = -(self.X.T @ (e / h))
        UL = U @ L
        if self.U0 is None:  # dh/db = -2 Omega u_t . X_{t-j}
            gb -= 2.0 * np.einsum("t,tj,tjk->k", dh, UL @ L.T, self.Xl)
        gL = 2.0 * (U * dh[:, None]).T @ UL
        g = np.concatenate([gb, [float(dh.sum()) * s2], gL[self.i, self.j]])
        return val, g / n


@dataclass
class RandomCoefficientResult(CoefMixin):
    """Fitted model returned by :func:`rcar` and :func:`charma`.

    Attributes
    ----------
    params, std_errors : pandas.Series
        ``_cons``, ``L1.ar`` ... (mean), ``sigma2`` and ``omega[i,j]``,
        with ``i`` and ``j`` the lags.
    vcov : pandas.DataFrame
    omega : pandas.DataFrame
        Covariance of the random coefficients.
    omega_boundary : bool
        Whether ``omega`` is singular. Its standard errors are then NaN
        and the others hold it fixed.
    sigma2 : float
    log_likelihood, aic, bic : float
    lr_constant : float
        Likelihood-ratio statistic against ``omega = 0``.
    lr_pvalue : float
        With one random coefficient, half the upper tail of chi-squared
        with one degree of freedom (the variance is on the boundary under
        the null); NaN with more.
    second_moment_root : float
        Largest modulus of the matrix that carries the second moments; the
        series has a finite variance when it is below one.
    conditional_variance, residuals, std_residuals : pandas.Series
    coef_path : pandas.DataFrame or None
        For :func:`rcar`: the coefficients of each period given the data
        up to that period.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(400)
    >>> for t in range(1, 400):
    ...     y[t] = (0.3 + 0.5 * rng.normal()) * y[t - 1] + rng.normal()
    >>> fit = sp.rcar(y, 1)
    >>> isinstance(fit, sp.RandomCoefficientResult), fit.coef_path.shape
    (True, (399, 1))
    """

    model: str
    params: pd.Series
    std_errors: pd.Series
    vcov: pd.DataFrame
    omega: pd.DataFrame
    omega_boundary: bool
    sigma2: float
    log_likelihood: float
    aic: float
    bic: float
    lr_constant: float
    lr_pvalue: float
    second_moment_root: float
    lags: List[int]
    order: List[int]
    n_obs: int
    vce: str
    converged: bool
    conditional_variance: pd.Series = field(repr=False)
    residuals: pd.Series = field(repr=False)
    std_residuals: pd.Series = field(repr=False)
    coef_path: Optional[pd.DataFrame] = field(repr=False, default=None)
    _state: Dict[str, Any] = field(repr=False, default_factory=dict)

    # both keys on the class (what the result can cite); each fit keeps the
    # one of its own model
    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "nicholls1982random",
        "tsay1987conditional",
    )

    def __post_init__(self) -> None:
        key = "nicholls1982random" if self.model == "rcar" else "tsay1987conditional"
        object.__setattr__(self, "_citation_keys", (key,))

    def _paths(
        self, y0: np.ndarray, e0: np.ndarray, steps: int, paths: int, rng: Any
    ) -> np.ndarray:
        m = y0.size
        y, e = np.empty((paths, m + steps)), np.empty((paths, m + steps))
        y[:, :m], e[:, :m] = y0, e0
        c = self.params.get("_cons", 0.0)
        phi = [self.params[f"L{j}.ar"] for j in self.lags]
        Om = self.omega.to_numpy(float)
        z = rng.standard_normal((paths, steps))
        source = y if self.model == "rcar" else e
        for t in range(m, m + steps):
            mean = np.full(paths, float(c))
            for f, j in zip(phi, self.lags):
                mean += f * y[:, t - j]
            u = np.column_stack([source[:, t - j] for j in self.order])
            h = self.sigma2 + np.einsum("pi,ij,pj->p", u, Om, u)
            e[:, t] = np.sqrt(h) * z[:, t - m]
            y[:, t] = mean + e[:, t]
        return y[:, m:]

    def simulate(
        self, n: int = 500, burnin: int = 200, seed: Optional[int] = 0
    ) -> np.ndarray:
        """One series of length ``n`` from the fitted model."""
        n = check_int(n, "n", "simulate", 1)
        burnin = check_int(burnin, "burnin", "simulate")
        m = max(self.lags + self.order)
        rng = np.random.default_rng(seed)
        zero = np.zeros(m)
        return self._paths(zero, zero, n + burnin, 1, rng)[0, burnin:]

    def forecast(
        self,
        horizon: int = 10,
        level: Levels = (80, 95),
        *,
        n_paths: int = 5000,
        seed: Optional[int] = 0,
    ) -> pd.DataFrame:
        """Forecasts, their standard deviation and prediction intervals.

        Returns
        -------
        pandas.DataFrame
            ``forecast`` (the linear autoregression, which is the mean of
            the model), ``std`` and the bounds from ``n_paths`` simulated
            futures. The estimates are taken as known.
        """
        horizon = check_int(horizon, "horizon", "forecast", 1)
        n_paths = check_int(n_paths, "n_paths", "forecast", 2)
        levels = normalise_levels(level)
        y = self._state["y"]
        m = max(self.lags + self.order)
        e = np.concatenate([np.zeros(m), self.residuals.to_numpy(float)])[-m:]
        rng = np.random.default_rng(seed)
        paths = self._paths(y[-m:], e, horizon, n_paths, rng)
        mean = list(y[-m:])
        for _ in range(horizon):
            mean.append(
                float(self.params.get("_cons", 0.0))
                + sum(self.params[f"L{j}.ar"] * mean[-j] for j in self.lags)
            )
        out = forecast_frame(
            np.asarray(mean[m:], dtype=float),
            levels,
            bounds=path_quantiles(paths, levels),
            index=future_index(self._state["index"], y.size, horizon),
        )
        out.insert(1, "std", paths.std(axis=0))
        return out

    def summary(self) -> str:
        """Estimates, the test of constant coefficients and stationarity."""
        title = (
            "Random-coefficient autoregression"
            if self.model == "rcar"
            else "CHARMA model"
        )
        what = "lags" if self.model == "rcar" else "lagged errors"
        test = f"LR against constant coefficients {self.lr_constant:.4f}"
        if np.isfinite(self.lr_pvalue):
            test += f" (p = {self.lr_pvalue:.4g})"
        lines = [
            f"{title}, mean lags {self.lags}, random coefficients on {what} "
            f"{self.order}",
            f"n = {self.n_obs}, log-likelihood {self.log_likelihood:.4f}, "
            f"AIC {self.aic:.4f}, BIC {self.bic:.4f}",
            test,
            f"second-moment root {self.second_moment_root:.4f}",
            "",
        ]
        return "\n".join(lines + self.coef_lines())

    def __repr__(self) -> str:
        return (
            f"RandomCoefficientResult(model={self.model!r}, lags={self.lags}, "
            f"order={self.order}, log_likelihood={self.log_likelihood:.6g}, "
            f"n_obs={self.n_obs})"
        )


def _lag_list(lags: Any, name: str, fn: str, minimum: int) -> List[int]:
    if np.isscalar(lags):
        return list(range(1, check_int(lags, name, fn, minimum) + 1))
    out = sorted({check_int(v, name, fn, 1) for v in lags})
    if len(out) < minimum:
        raise MethodIncompatibility(
            f"{fn}: {name} is empty.",
            recovery_hint=f"{name}=1, or a list of lags.",
        )
    return out


def _second_moment_root(
    lags: List[int], phi: np.ndarray, order: List[int], Om: np.ndarray, rcar: bool
) -> float:
    """Spectral radius of ``F kron F + E[D kron D]`` (``F`` the companion
    matrix, ``D`` its random part); for CHARMA the larger of that of the
    mean and of the errors."""
    p, m = max(lags + [0]), max(order)
    size = max(p, m) if rcar else p
    F = np.zeros((max(size, 1),) * 2)
    for j, f in zip(lags, phi):
        F[0, j - 1] = f
    F[1:, :-1] += np.eye(F.shape[0] - 1)

    def with_random(F: np.ndarray) -> float:
        s = F.shape[0]
        M = np.kron(F, F)
        for a, i in enumerate(order):
            for b, j in enumerate(order):
                M[0, (i - 1) * s + j - 1] += Om[a, b]
        return float(np.abs(np.linalg.eigvals(M)).max())

    if rcar:
        return with_random(F)
    G = np.zeros((m, m))
    G[1:, :-1] += np.eye(m - 1)
    return max(with_random(G), float(np.abs(np.linalg.eigvals(F)).max()) ** 2)


def _fit(
    fn: str,
    y: Any,
    data: Optional[pd.DataFrame],
    lags: List[int],
    order: List[int],
    constant: bool,
    covariance: str,
    vce: str,
) -> RandomCoefficientResult:
    check_choice(covariance, "covariance", fn, ("full", "diagonal"))
    check_choice(vce, "vce", fn, ("oim", "opg", "robust"))
    values, index, name = read_series(y, data, fn=fn)
    if np.ptp(values) == 0:
        raise DataInsufficient(
            f"{fn}: the series is constant.", recovery_hint="Check the column."
        )
    unit = float(values.std())
    n_par = len(lags) + int(constant) + 1
    n_par += len(order) if covariance == "diagonal" else _tri(len(order))
    if values.size - max(lags + [0]) - max(order) <= n_par + 2:
        raise DataInsufficient(
            f"{fn}: {values.size} observations are too few for {n_par} " "parameters.",
            recovery_hint="Use fewer lags.",
        )
    args = (lags, order, constant, fn == "charma", covariance == "diagonal")
    lik = _Likelihood(values / unit, *args)
    k, m = lik.k, lik.m
    b0 = _lstsq(lik.X, lik.y, rcond=None)[0] if k else np.zeros(0)
    s0 = float(np.mean((lik.y - lik.X @ b0) ** 2))
    diag = (lik.i == lik.j).astype(float)
    best = None
    for share in (0.5, 0.1, 0.9):
        size = np.sqrt(share * s0 / m)  # the series has unit variance
        r0 = np.concatenate([b0, [np.log((1.0 - share) * s0)], size * diag])
        res = optimize.minimize(
            lik.objective, r0, jac=True, method="BFGS", options={"gtol": 1e-9}
        )
        if best is None or res.fun < best.fun - 1e-12:
            best = res
    assert best is not None
    b, s2, v, _ = lik.free(best.x)
    Om = lik.omega(v)
    eig = np.linalg.eigvalsh(Om)
    edge = bool(eig.min() < 1e-7)
    converged = bool(np.abs(best.jac).max() < 1e-5)
    # natural parameters of the scaled series, then of the series
    theta = np.concatenate([b, [s2], v])
    natural = np.concatenate([np.full(k, 0.1), [s2], np.full(v.size, 0.1)])
    if not edge:

        def negative(t: np.ndarray) -> float:
            return float(-lik.terms(t).sum())

        theta = _sd.polish(negative, negative, lik.terms, theta, natural)
        b, s2, v = theta[:k], float(theta[k]), theta[k + 1 :]
        Om = lik.omega(v)
        eig = np.linalg.eigvalsh(Om)
    if edge:

        def part(t: np.ndarray) -> np.ndarray:
            return lik.terms(np.concatenate([t, v]))

        sub = likelihood_vcov(part, theta[: k + 1], natural[: k + 1], vce)
        V = np.full((theta.size,) * 2, np.nan)
        if sub is not None:
            V[: k + 1, : k + 1] = sub
        warnings.warn(
            f"{fn}: the covariance of the random coefficients is singular at "
            "the maximum. Its standard errors are not given and the others "
            "hold it fixed.",
            ConvergenceWarning,
            stacklevel=4,
        )
    else:
        full = likelihood_vcov(lik.terms, theta, natural, vce)
        V = np.full((theta.size,) * 2, np.nan) if full is None else full
    if not converged:
        warnings.warn(
            f"{fn}: the likelihood was not maximised to the tolerance.",
            ConvergenceWarning,
            stacklevel=4,
        )
    q = np.ones(theta.size)
    if constant:
        q[0] = unit
    q[k] = unit**2
    if fn == "rcar":  # omega multiplies squares of the series: free of units
        pass
    theta, V = theta * q, V * np.outer(q, q)
    labels = (["_cons"] if constant else []) + [f"L{j}.ar" for j in lags]
    labels += ["sigma2"] + [
        f"omega[{order[a]},{order[c]}]" for a, c in zip(lik.i, lik.j)
    ]
    e, h, U, _ = lik.parts(b, s2, v)
    n = e.size
    ll = float(lik.terms(np.concatenate([b, [s2], v])).sum()) - n * np.log(unit)
    ll0 = -0.5 * n * (np.log(2.0 * np.pi * s0) + 1.0) - n * np.log(unit)
    lr = max(2.0 * (ll - ll0), 0.0)
    idx = index[lik.start :] if index is not None else None
    if idx is None:
        idx = pd.RangeIndex(lik.start, values.size)
    path = None
    if fn == "rcar":
        delta = (U @ Om) * (e / h)[:, None]
        base = np.array(
            [b[int(constant) + lags.index(j)] if j in lags else 0.0 for j in order]
        )
        path = pd.DataFrame(
            base + delta, index=idx, columns=[f"L{j}.ar" for j in order]
        )
    return RandomCoefficientResult(
        model=fn,
        params=pd.Series(theta, index=labels),
        std_errors=pd.Series(np.sqrt(np.diag(V)), index=labels),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        omega=pd.DataFrame(Om, index=order, columns=order),
        omega_boundary=edge,
        sigma2=float(s2 * unit**2),
        log_likelihood=ll,
        aic=float(-2.0 * ll + 2.0 * theta.size),
        bic=float(-2.0 * ll + np.log(n) * theta.size),
        lr_constant=float(lr),
        lr_pvalue=float(0.5 * stats.chi2.sf(lr, 1)) if m == 1 else float("nan"),
        second_moment_root=_second_moment_root(
            lags, b[int(constant) :], order, Om, fn == "rcar"
        ),
        lags=lags,
        order=order,
        n_obs=int(n),
        vce=vce,
        converged=converged,
        conditional_variance=pd.Series(h * unit**2, index=idx, name=name),
        residuals=pd.Series(e * unit, index=idx, name=name),
        std_residuals=pd.Series(e / np.sqrt(h), index=idx, name=name),
        coef_path=path,
        _state={"y": values, "index": index},
    )


def _tri(m: int) -> int:
    return m * (m + 1) // 2


@records_call("rcar")
def rcar(
    y: Any,
    lags: Union[int, Sequence[int]] = 1,
    *,
    data: Optional[pd.DataFrame] = None,
    random_lags: Union[None, int, Sequence[int]] = None,
    constant: bool = True,
    covariance: str = "full",
    vce: str = "oim",
) -> RandomCoefficientResult:
    """Random-coefficient autoregression by conditional likelihood.

    ``y_t = c + sum_j (phi_j + d_jt) y_{t-j} + e_t`` with ``d_t ~ N(0,
    Omega)`` drawn anew each period, independent of ``e_t ~ N(0,
    sigma2)``. Given the past, ``y_t`` is normal with variance ``sigma2 +
    x_t' Omega x_t``.

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series in time order, or a column name with ``data=``.
    lags : int or list of int, default 1
        An int ``p`` for lags 1 to ``p``, or the lags themselves.
    data : pandas.DataFrame, optional
    random_lags : int or list of int, optional
        Lags whose coefficient is random; default all of ``lags``.
    constant : bool, default True
    covariance : {'full', 'diagonal'}, default 'full'
        ``Omega`` free, or with uncorrelated coefficients.
    vce : {'oim', 'opg', 'robust'}, default 'oim'
        Observed information, outer product of the scores or the sandwich
        (without Stata's ``N/(N-1)``).

    Returns
    -------
    RandomCoefficientResult

    Raises
    ------
    MethodIncompatibility
        Options that cannot be used.
    DataInsufficient
        Too few observations or a constant series.

    Notes
    -----
    The coefficients are drawn independently each period. For coefficients
    that drift, use a state-space model (``sp.tvp_var``). The level of the
    series matters here: the variance grows with ``y``, not with its
    distance to the mean. R's ``NTS::rcAR`` (1.1.3) uses a variance that is
    linear in the lagged values instead of quadratic, so its estimates
    differ.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> y = np.zeros(800)
    >>> for t in range(1, 800):
    ...     y[t] = (0.3 + 0.5 * rng.normal()) * y[t - 1] + rng.normal()
    >>> fit = sp.rcar(y, 1)
    >>> bool(fit.lr_pvalue < 0.001), bool(abs(fit.params["omega[1,1]"] - 0.25) < 0.1)
    (True, True)

    References
    ----------
    [@nicholls1982random]
    """
    lag_list = _lag_list(lags, "lags", "rcar", 1)
    rand = (
        lag_list
        if random_lags is None
        else _lag_list(random_lags, "random_lags", "rcar", 1)
    )
    return _fit("rcar", y, data, lag_list, rand, bool(constant), covariance, vce)


@records_call("charma")
def charma(
    y: Any,
    ar: Union[int, Sequence[int]] = 0,
    order: Union[int, Sequence[int]] = 1,
    *,
    data: Optional[pd.DataFrame] = None,
    constant: bool = True,
    covariance: str = "full",
    vce: str = "oim",
) -> RandomCoefficientResult:
    """Conditional heteroscedastic ARMA (CHARMA) volatility model.

    ``y_t = c + sum_j phi_j y_{t-j} + a_t`` and ``a_t = sum_i d_it a_{t-i}
    + eta_t`` with ``d_t ~ N(0, Omega)`` and ``eta_t ~ N(0, sigma2)``
    independent. Given the past ``a_t`` is normal with variance ``sigma2 +
    u_t' Omega u_t``, ``u_t`` the ``order`` lagged errors. With a diagonal
    ``Omega`` this is the ARCH model; the off-diagonal elements add cross
    products of the lagged errors.

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series in time order, or a column name with ``data=``.
    ar : int or list of int, default 0
        Autoregressive lags of the mean.
    order : int or list of int, default 1
        Lagged errors with a random coefficient.
    data : pandas.DataFrame, optional
    constant : bool, default True
    covariance : {'full', 'diagonal'}, default 'full'
    vce : {'oim', 'opg', 'robust'}, default 'oim'

    Returns
    -------
    RandomCoefficientResult

    Raises
    ------
    MethodIncompatibility
        Options that cannot be used.
    DataInsufficient
        Too few observations or a constant series.

    Notes
    -----
    The likelihood conditions on the first ``max(ar) + max(order)``
    observations, so that every lagged error is computed and none is set
    to a starting value. ``sp.garch(p=order, q=0)`` sets them and uses the
    whole sample; its estimates are close but not equal to
    ``covariance='diagonal'``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> a = np.zeros(1000)
    >>> for t in range(2, 1000):
    ...     d = rng.normal(size=2) * [0.5, 0.4]
    ...     a[t] = d[0] * a[t - 1] + d[1] * a[t - 2] + rng.normal()
    >>> fit = sp.charma(a, order=2)
    >>> list(fit.omega.columns), fit.omega_boundary
    ([1, 2], False)

    References
    ----------
    [@tsay1987conditional]
    """
    ar_list = [] if np.isscalar(ar) and ar == 0 else _lag_list(ar, "ar", "charma", 0)
    order_list = _lag_list(order, "order", "charma", 1)
    return _fit("charma", y, data, ar_list, order_list, bool(constant), covariance, vce)
