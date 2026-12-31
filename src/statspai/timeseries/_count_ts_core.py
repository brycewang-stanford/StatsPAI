"""Recursions, densities and the result base of the count time-series
models (``sp.glarma``, ``sp.acm``)."""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit, gammaln, xlogy

from .._deferred import stats
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _garch_numerics as _gn
from . import _smooth_derivs as _sd
from ._nlts_common import CoefMixin, check_int, likelihood_vcov

#: families by code; the code is what the compiled loop sees
FAMILIES = {"poisson": 0, "negbin": 1, "binomial": 2, "double_poisson": 3}
RESIDUALS = {"pearson": 0, "score": 1, "identity": 2}


def _glarma_loop(
    y: np.ndarray,
    eta: np.ndarray,
    phi: np.ndarray,
    phi_lag: np.ndarray,
    theta: np.ndarray,
    theta_lag: np.ndarray,
    family: int,
    kind: int,
    shape: float,
    trials: np.ndarray,
) -> np.ndarray:
    """``W_t = eta_t + Z_t``; ``Z`` and the errors are zero before the
    sample. NaN from the first period in which ``W`` overflows."""
    n = y.size
    Z = np.zeros(n)
    e = np.zeros(n)
    W = np.full(n, np.nan)
    for t in range(n):
        z = 0.0
        for i in range(phi.size):
            j = t - phi_lag[i]
            if j >= 0:
                z += phi[i] * (Z[j] + e[j])
        for i in range(theta.size):
            j = t - theta_lag[i]
            if j >= 0:
                z += theta[i] * e[j]
        w = eta[t] + z
        if not (-200.0 < w < 200.0):
            return W
        if family == 2:
            p = 1.0 / (1.0 + math.exp(-w))
            mu = trials[t] * p
            v = mu * (1.0 - p)
        else:
            mu = math.exp(w)
            v = mu if family == 0 else mu + mu * mu / shape
        if not v > 0.0:
            return W
        d = y[t] - mu
        if kind == 0:
            d = d / math.sqrt(v)
        elif kind == 1:
            d = d / (v if family == 2 else mu)
        Z[t], e[t], W[t] = z, d, w
    return W


def _acm_loop(
    r: np.ndarray, omega: float, alpha: np.ndarray, gamma: np.ndarray, start: float
) -> np.ndarray:
    """``lam_t = omega + sum alpha_i r_{t-i} + sum gamma_j lam_{t-j}`` with
    ``lam = start`` for the first ``max(p, q)`` periods."""
    n = r.size
    m = max(alpha.size, gamma.size)
    lam = np.full(n, start)
    for t in range(m, n):
        v = omega
        for i in range(alpha.size):
            v += alpha[i] * r[t - 1 - i]
        for j in range(gamma.size):
            v += gamma[j] * lam[t - 1 - j]
        lam[t] = v
    return lam


_COMPILED: Dict[str, Callable[..., np.ndarray]] = {}


def kernel(name: str) -> Callable[..., np.ndarray]:
    """The compiled loop, or the plain one when numba is missing."""
    if name not in _COMPILED:
        loops: Dict[str, Callable[..., np.ndarray]]
        loops = {"glarma": _glarma_loop, "acm": _acm_loop}
        plain = loops[name]
        try:
            from numba import njit  # type: ignore[import-untyped]

            _COMPILED[name] = njit(cache=True)(plain)
        except ImportError:  # pragma: no cover - numba is a dependency
            _COMPILED[name] = plain
    return _COMPILED[name]


def log_density(
    y: np.ndarray, mu: np.ndarray, family: str, shape: float, trials: np.ndarray
) -> np.ndarray:
    """Log probability of every count."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if family == "poisson":
            return np.asarray(xlogy(y, mu) - mu - gammaln(y + 1.0))
        if family == "negbin":
            a = shape
            return np.asarray(
                gammaln(y + a)
                - gammaln(a)
                - gammaln(y + 1.0)
                - a * np.log1p(mu / a)
                + xlogy(y, mu / (a + mu))
            )
        if family == "binomial":
            p = mu / trials
            choose = (
                gammaln(trials + 1.0) - gammaln(y + 1.0) - gammaln(trials - y + 1.0)
            )
            return np.asarray(choose + xlogy(y, p) + xlogy(trials - y, 1.0 - p))
        # Efron's double Poisson with his approximate normalising constant
        s = shape
        c = np.log1p((1.0 - s) / (12.0 * mu * s) * (1.0 + 1.0 / (mu * s)))
        return np.asarray(
            0.5 * np.log(s)
            - s * mu
            - y
            + xlogy(y, y)
            - gammaln(y + 1.0)
            + s * (y + xlogy(y, mu) - xlogy(y, y))
            - c
        )


def variance(
    mu: np.ndarray, family: str, shape: float, trials: np.ndarray
) -> np.ndarray:
    """Conditional variance of the family."""
    if family == "poisson":
        return mu
    if family == "negbin":
        return np.asarray(mu + mu * mu / shape)
    if family == "binomial":
        return np.asarray(mu * (1.0 - mu / trials))
    return np.asarray(mu / shape)


def scaled_error(
    y: np.ndarray,
    mu: np.ndarray,
    family: str,
    shape: float,
    trials: np.ndarray,
    residuals: str,
) -> np.ndarray:
    """The error of the GLARMA recursion (see ``_glarma_loop``)."""
    d = y - mu
    if residuals == "identity":
        return cast(np.ndarray, d)
    v = variance(mu, family, shape, trials)
    if residuals == "pearson":
        return np.asarray(d / np.sqrt(v))
    return np.asarray(d / (v if family == "binomial" else mu))


def cdf(
    y: np.ndarray, mu: np.ndarray, family: str, shape: float, trials: np.ndarray
) -> np.ndarray:
    """``P(Y <= y)``; zero below zero."""
    if family == "poisson":
        return np.asarray(stats.poisson.cdf(y, mu))
    if family == "negbin":
        return np.asarray(stats.nbinom.cdf(y, shape, shape / (shape + mu)))
    if family == "binomial":
        return np.asarray(stats.binom.cdf(y, trials, mu / trials))
    top = int(max(y.max(), 0.0))
    grid = np.arange(top + 1.0)[:, None]
    P = np.exp(log_density(grid, mu[None, :], family, shape, trials[None, :]))
    C = np.vstack([np.zeros(mu.size), np.minimum(np.cumsum(P, axis=0), 1.0)])
    return np.asarray(C[np.maximum(y.astype(int), -1) + 1, np.arange(mu.size)])


def draw(
    rng: np.random.Generator,
    mu: np.ndarray,
    family: str,
    shape: float,
    trials: np.ndarray,
) -> np.ndarray:
    """Random counts."""
    if family == "poisson":
        return np.asarray(rng.poisson(mu), dtype=float)
    if family == "negbin":
        return np.asarray(
            rng.poisson(rng.gamma(shape, 1.0, mu.shape) * mu / shape), dtype=float
        )
    if family == "binomial":
        return np.asarray(
            rng.binomial(trials.astype(int), mu / trials, mu.shape), dtype=float
        )
    top = int(np.ceil(mu.max() + 12.0 * np.sqrt(mu.max() / shape) + 20.0))
    grid = np.arange(top + 1.0)
    out = np.empty(mu.size)
    flat = mu.ravel()
    for part in np.array_split(np.arange(flat.size), max(1, flat.size // 2000)):
        P = np.exp(
            log_density(grid[None, :], flat[part][:, None], family, shape, np.ones(1))
        )
        C = np.cumsum(P, axis=1)
        u = rng.random(part.size) * C[:, -1]
        out[part] = np.minimum((C < u[:, None]).sum(axis=1), top)
    return out.reshape(mu.shape)


def check_counts(values: np.ndarray, fn: str) -> None:
    """Refuse anything but whole numbers from zero."""
    bad = (values < 0) | (values != np.round(values))
    if np.any(bad):
        raise MethodIncompatibility(
            f"{fn}: y must hold counts (0, 1, 2, ...); {int(bad.sum())} value(s) "
            "are not.",
            recovery_hint="Use the raw counts, not rates or logs; put exposure in "
            "offset= or trials=.",
        )
    if np.ptp(values) == 0:
        raise DataInsufficient(
            f"{fn}: the series is constant.", recovery_hint="Check the column."
        )


def read_exog(
    exog: Any, data: Optional[pd.DataFrame], index: Any, n: int, fn: str
) -> Tuple[np.ndarray, List[str]]:
    """Regressors as a matrix with ``n`` rows, and their names."""
    if exog is None:
        return np.empty((n, 0)), []
    if isinstance(exog, str):
        exog = [exog]
    if isinstance(exog, (list, tuple)) and all(isinstance(v, str) for v in exog):
        missing = [v for v in exog if data is None or v not in data.columns]
        if missing:
            raise MethodIncompatibility(
                f"{fn}: exog {missing} not found in data.",
                recovery_hint="Pass data= with those columns.",
            )
        assert data is not None
        exog = data[list(exog)]
    if isinstance(exog, pd.Series):
        exog = exog.to_frame()
    if isinstance(exog, pd.DataFrame):
        names = [str(c) for c in exog.columns]
        if index is not None and len(exog) != n and index.isin(exog.index).all():
            exog = exog.loc[index]
        X = exog.to_numpy(dtype=float)
    else:
        X = np.asarray(exog, dtype=float)
        X = X[:, None] if X.ndim == 1 else X
        names = [f"x{i + 1}" for i in range(X.shape[1])]
    if X.shape[0] != n or not np.all(np.isfinite(X)):
        raise MethodIncompatibility(
            f"{fn}: exog has {X.shape[0]} rows for {n} observations, or missing "
            "values.",
            recovery_hint="Align it with y and fill or drop the missing rows.",
        )
    return X, names


def check_rank(X: np.ndarray, names: Sequence[str], fn: str) -> None:
    """Refuse collinear regressors (a constant one among them)."""
    if X.shape[1] < 1:
        return
    size = np.sqrt(np.mean(X * X, axis=0))
    if np.all(size > 0):
        unit = X / size
        eig = np.linalg.eigvalsh(unit.T @ unit / X.shape[0])
        if eig[0] > 1e-11 * X.shape[1]:
            return
    raise IdentificationFailure(
        f"{fn}: the regressors {list(names)} are collinear.",
        recovery_hint="Drop one of them; the constant is added already.",
    )


def maximise(
    terms: Callable[[np.ndarray], np.ndarray],
    starts: Sequence[np.ndarray],
    scale: np.ndarray,
    bounds: Sequence[Tuple[float, float]],
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Maximum of ``sum terms(theta)`` over the starts, with bounds, then
    Newton steps. Returns ``(theta, log-likelihood, at_bound)``."""
    lo = np.array([b[0] for b in bounds]) / scale
    hi = np.array([b[1] for b in bounds]) / scale

    def value(theta: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            v = float(-terms(theta).sum())
        return v if np.isfinite(v) else 1e10

    def obj(u: np.ndarray) -> float:
        return value(u * scale)

    def grad(u: np.ndarray) -> np.ndarray:
        g = np.empty(u.size)
        for i in range(u.size):
            h = 1e-6 * max(abs(u[i]), 1.0)
            up, dn = u.copy(), u.copy()
            up[i], dn[i] = min(u[i] + h, hi[i]), max(u[i] - h, lo[i])
            g[i] = (obj(up) - obj(dn)) / (up[i] - dn[i])
        return g

    best: Tuple[float, Optional[np.ndarray]] = (np.inf, None)
    for s in starts:
        res = optimize.minimize(
            obj,
            np.clip(s / scale, lo, hi),
            jac=grad,
            method="L-BFGS-B",
            bounds=list(zip(lo, hi)),
            options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 500},
        )
        if res.fun < best[0] - 1e-9:
            best = (float(res.fun), np.asarray(res.x))
    assert best[1] is not None
    u = best[1]
    at = (u <= lo + 1e-7) | (u >= hi - 1e-7)
    theta = u * scale
    free = np.flatnonzero(~at)

    def full(r: np.ndarray) -> np.ndarray:
        out = theta.copy()
        out[free] = r
        return cast(np.ndarray, out)

    lo_f, hi_f = lo[free] * scale[free], hi[free] * scale[free]

    def guarded(r: np.ndarray) -> float:
        inside = np.all(r >= lo_f) and np.all(r <= hi_f)
        return value(full(r)) if inside else 1e10

    if free.size:
        r = _gn.newton_polish(
            guarded,
            lambda r: value(full(r)),
            lambda r: terms(full(r)),
            theta[free],
            scale[free],
        )
        r = _sd.polish(
            guarded,
            lambda r: value(full(r)),
            lambda r: terms(full(r)),
            r,
            scale[free],
        )
        theta = full(r)
    return theta, -value(theta), at


def no_overdispersion(
    terms: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, loglik: float, fn: str
) -> bool:
    """Whether the negative binomial (last parameter its size) fits no
    better than its Poisson limit; warns when so."""
    limit = theta.copy()
    limit[-1] = 1e7
    if loglik - float(terms(limit).sum()) > 1e-3:
        return False
    warnings.warn(
        f"{fn}: the counts are not more dispersed than a Poisson: the size "
        "parameter of the negative binomial has no finite estimate and gets no "
        "standard error. Use family='poisson'.",
        ConvergenceWarning,
        stacklevel=4,
    )
    return True


def covariance(
    terms: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    at: np.ndarray,
    scale: np.ndarray,
    vce: str,
    fn: str,
) -> np.ndarray:
    """Covariance of the parameters off their bounds; NaN for the others."""
    free = np.flatnonzero(~at)

    def sub(r: np.ndarray) -> np.ndarray:
        out = theta.copy()
        out[free] = r
        return terms(out)

    V = np.full((theta.size,) * 2, np.nan)
    with np.errstate(all="ignore"):
        part = likelihood_vcov(sub, theta[free], scale[free], vce)
    if part is None:
        warnings.warn(
            f"{fn}: the information matrix is not positive definite; standard "
            "errors set to NaN.",
            ConvergenceWarning,
            stacklevel=5,
        )
        return V
    V[np.ix_(free, free)] = part
    return V


class CountSeriesResult(CoefMixin):
    """What the count models share: fit, randomness checks, forecasts."""

    family: str
    shape: Optional[float]
    fitted: pd.Series
    _state: Dict[str, Any]

    def _density_args(self) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        y = np.asarray(self._state["y"][self._state["first"] :], dtype=float)
        trials = np.asarray(self._state["trials"][self._state["first"] :], dtype=float)
        mu = self.fitted.to_numpy(float)
        return y, mu, float(self.shape or 1.0), trials

    def pit(self, bins: int = 10) -> pd.Series:
        """Non-randomised probability integral transform.

        The share of the predictive distributions' mass in each of
        ``bins`` equal intervals: all close to ``1 / bins`` when the
        conditional distribution is right, U-shaped when the counts are
        more dispersed than the model.
        """
        bins = check_int(bins, "bins", "pit", 2)
        y, mu, shape, trials = self._density_args()
        hi = cdf(y, mu, self.family, shape, trials)
        lo = np.where(y > 0, cdf(y - 1.0, mu, self.family, shape, trials), 0.0)
        u = np.linspace(0.0, 1.0, bins + 1)[:, None]
        F = np.clip((u - lo) / np.maximum(hi - lo, 1e-300), 0.0, 1.0).mean(axis=1)
        return pd.Series(np.diff(F), index=np.arange(1, bins + 1), name="pit")

    def _forecast_table(
        self, paths: np.ndarray, means: np.ndarray, level: Any
    ) -> pd.DataFrame:
        from ._forecast_common import (
            forecast_frame,
            future_index,
            normalise_levels,
            path_quantiles,
        )

        levels = normalise_levels(level)
        return forecast_frame(
            means,
            levels,
            bounds=path_quantiles(paths, levels),
            index=future_index(
                self._state["index"], self._state["y"].size, paths.shape[1]
            ),
        )


def logit_or_log(W: np.ndarray, family: str, trials: np.ndarray) -> np.ndarray:
    """Mean from the linear predictor."""
    return np.asarray(trials * expit(W) if family == "binomial" else np.exp(W))
