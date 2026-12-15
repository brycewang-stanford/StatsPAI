"""Forecasts and volatility impulse responses of the models of
:func:`statspai.mgarch`.

Every fitted model hands its result one object with ``covariance(h)`` (the
forecast covariance matrices of dates T + 1 .. T + h) and, where the
covariance is linear in the past cross products, ``impulse(shock, base,
h)``.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np

from ..exceptions import MethodIncompatibility, NumericalInstability


def check_horizon(horizon: int, who: str) -> int:
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise MethodIncompatibility(
            f"{who}: horizon must be a positive integer, got {horizon!r}.",
            recovery_hint="Use horizon=1 for the next date.",
        )
    return int(horizon)


class LinearCovariance:
    """``H_t = const + sum_j op(A_j, e e') + sum_j op(B_j, H)`` with
    ``op(G, M) = G' M G`` (BEKK) or the elementwise product (VECH,
    EWMA)."""

    def __init__(
        self,
        const: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
        e: np.ndarray,
        H: np.ndarray,
        elementwise: bool,
    ) -> None:
        self.const, self.A, self.B = const, A, B
        self.elementwise = elementwise
        q, p = len(A), len(B)
        #: latest first
        self.last_ee = [np.outer(e[-1 - j], e[-1 - j]) for j in range(q)]
        self.last_H = [H[-1 - j] for j in range(p)]

    def op(self, G: np.ndarray, M: np.ndarray) -> np.ndarray:
        out: np.ndarray = G * M if self.elementwise else G.T @ M @ G
        return out

    def _run(
        self, const: np.ndarray, ee: List[np.ndarray], H: List[np.ndarray], h: int
    ) -> np.ndarray:
        out = []
        for _ in range(h):
            v = const.copy()
            for G, M in zip(self.A, ee):
                v = v + self.op(G, M)
            for G, M in zip(self.B, H):
                v = v + self.op(G, M)
            out.append(v)
            # the expected outer product of a future shock is its covariance
            ee = [v] + ee[:-1]
            H = [v] + H[:-1]
        return np.array(out)

    def covariance(self, h: int) -> np.ndarray:
        return self._run(self.const, list(self.last_ee), list(self.last_H), h)

    def impulse(self, shock: np.ndarray, base: np.ndarray, h: int) -> np.ndarray:
        zero = np.zeros_like(self.const)
        ee = [np.outer(shock, shock) - base] + [zero] * (len(self.A) - 1)
        return self._run(zero, ee, [zero] * len(self.B), h)

    def unconditional(self) -> Optional[np.ndarray]:
        k = self.const.shape[0]
        if self.elementwise:
            denom = 1.0 - self.A.sum(axis=0) - self.B.sum(axis=0)
            if np.min(denom) <= 1e-10:
                return None
            S = self.const / denom
        else:
            from ._mgarch_models import persistence_bekk

            if not persistence_bekk(self.A, self.B) < 1.0:
                return None
            K = np.eye(k * k)
            for G in list(self.A) + list(self.B):
                K = K - np.kron(G.T, G.T)
            S = np.linalg.solve(K, self.const.ravel()).reshape(k, k)
        out: np.ndarray = (S + S.T) / 2.0
        return out


def garch_variance_forecast(
    omega: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    e: np.ndarray,
    h: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Side-by-side univariate forecasts; ``omega`` is (horizon, k)."""
    q, p = alpha.shape[0], beta.shape[0]
    e2 = [e[-1 - j] ** 2 for j in range(q)]
    s2 = [h[-1 - j] for j in range(p)]
    out = []
    for step in range(horizon):
        v = np.array(omega[step], float)
        for j in range(q):
            v = v + alpha[j] * e2[j]
        for j in range(p):
            v = v + beta[j] * s2[j]
        out.append(v)
        e2, s2 = ([v] + e2)[:q], ([v] + s2)[:p]
    return np.array(out)


class CorrelationForecast:
    """``H = D R D`` with separate forecasts of the standard deviations and
    of the correlation matrix. The correlation forecast is ``Rbar + rho^(j
    - 1) (R_{T+1} - Rbar)``: the recursion with every future ``z z'``
    replaced by its conditional correlation, as rmgarch does."""

    def __init__(
        self,
        variances: Callable[..., np.ndarray],
        R_next: np.ndarray,
        R_bar: np.ndarray,
        rho: float,
    ) -> None:
        self.variances, self.rho = variances, rho
        self.R_next, self.R_bar = R_next, R_bar

    def correlation(self, h: int) -> np.ndarray:
        w = self.rho ** np.arange(h)
        out: np.ndarray = self.R_bar + w[:, None, None] * (self.R_next - self.R_bar)
        i = np.arange(self.R_bar.shape[0])
        out[:, i, i] = 1.0
        return out

    def covariance(self, h: int, **kw: np.ndarray) -> np.ndarray:
        sd = np.sqrt(self.variances(h, **kw))
        out: np.ndarray = self.correlation(h) * sd[:, :, None] * sd[:, None, :]
        return out


class AngleForecast(CorrelationForecast):
    """Angles revert to their mean at the rate ``a + b``."""

    def __init__(
        self,
        variances: Callable[..., np.ndarray],
        theta_next: np.ndarray,
        theta_bar: np.ndarray,
        rho: float,
        k: int,
    ) -> None:
        from ._mgarch_angles import factor_of

        self.variances, self.rho, self.k = variances, rho, k
        self.theta_next, self.theta_bar = theta_next, theta_bar
        self._factor = factor_of

    def correlation(self, h: int) -> np.ndarray:
        w = self.rho ** np.arange(h)
        th = self.theta_bar + w[:, None] * (self.theta_next - self.theta_bar)
        X = self._factor(th, self.k)
        out: np.ndarray = np.einsum("tmi,tmj->tij", X, X)
        return out


class FactorForecast:
    """``H = A diag(v) A'`` with a fixed loading matrix and univariate
    variance forecasts (GO-GARCH; Cholesky volatility with the last
    coefficients held)."""

    def __init__(
        self,
        A: np.ndarray,
        variances: Callable[..., np.ndarray],
        alpha: np.ndarray,
        beta: np.ndarray,
        uncond: Optional[np.ndarray] = None,
    ) -> None:
        self.A, self.variances = A, variances
        self.alpha, self.beta, self.uncond = alpha, beta, uncond

    def covariance(self, h: int) -> np.ndarray:
        out: np.ndarray = np.einsum("ik,tk,jk->tij", self.A, self.variances(h), self.A)
        return out

    def impulse(self, shock: np.ndarray, base: np.ndarray, h: int) -> np.ndarray:
        Ai = np.linalg.inv(self.A)
        k = shock.size
        first = (Ai @ shock) ** 2 - np.diag(Ai @ base @ Ai.T)
        q, p = self.alpha.shape[0], self.beta.shape[0]
        zero = np.zeros(k)
        e2, s2 = [first] + [zero] * (q - 1), [zero] * p
        out = []
        for _ in range(h):
            v = sum((self.alpha[j] * e2[j] for j in range(q)), np.zeros(k))
            v = v + sum((self.beta[j] * s2[j] for j in range(p)), np.zeros(k))
            out.append(v)
            e2, s2 = ([v] + e2)[:q], ([v] + s2)[:p]
        paths = np.array(out)
        res: np.ndarray = np.einsum("ik,tk,jk->tij", self.A, paths, self.A)
        return res

    def unconditional(self) -> Optional[np.ndarray]:
        if self.uncond is None:
            return None
        out: np.ndarray = (self.A * self.uncond) @ self.A.T
        return out


def require_positive(H: np.ndarray, who: str) -> np.ndarray:
    if not (np.all(np.isfinite(H)) and np.min(np.linalg.eigvalsh(H)) > 0.0):
        raise NumericalInstability(
            f"{who}: a forecast covariance matrix is not positive definite.",
            recovery_hint="The diagonal VECH model does not guarantee positive "
            "definite forecasts; use model='bekk' or 'dcc'.",
        )
    return H
