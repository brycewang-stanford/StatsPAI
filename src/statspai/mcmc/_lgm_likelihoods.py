"""Hyperpriors and likelihoods of the latent Gaussian models in ``_lgm.py``:
priors of log precisions, and the log density of the outcomes given the
linear predictor with its derivatives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from scipy import special

from ..exceptions import MethodIncompatibility

_LOG_2PI = float(np.log(2.0 * np.pi))


# ---------------------------------------------------------------- hyperpriors


@dataclass
class Hyper:
    """One hyperparameter on its internal (unbounded) scale."""

    name: str
    log_prior: Callable[[float], float]
    natural: Callable[[np.ndarray], np.ndarray]
    start: float
    prior_text: str


def precision_prior(spec: Any, what: str) -> Tuple[Callable[[float], float], str]:
    """Log density of ``log tau`` for a prior stated on the precision or on
    the standard deviation ``tau^{-1/2}``."""
    if isinstance(spec, str) or not isinstance(spec, (tuple, list)) or not spec:
        raise MethodIncompatibility(
            f"{what}: prior must be a tuple such as ('pc', 1, 0.01), "
            f"('gamma', 1, 5e-5), ('half_cauchy', 1) or ('half_normal', 1); "
            f"got {spec!r}.",
            recovery_hint="Pass ('pc', u, a) for P(sd > u) = a.",
        )
    kind, args = str(spec[0]), [float(v) for v in spec[1:]]
    need = {
        "gamma": 2,
        "pc": 2,
        "half_cauchy": 1,
        "half_normal": 1,
        "exponential": 1,
    }
    if kind not in need or len(args) != need[kind] or any(not a > 0 for a in args):
        raise MethodIncompatibility(
            f"{what}: prior {spec!r} is not one of ('pc', u, a), "
            "('gamma', shape, rate), ('half_cauchy', scale), "
            "('half_normal', scale), ('exponential', rate), all arguments "
            "positive.",
            recovery_hint="('pc', 1, 0.01) says P(sd > 1) = 0.01.",
        )
    if kind == "gamma":
        a, b = args
        c = a * np.log(b) - special.gammaln(a)
        return (
            lambda t: float(c + a * t - b * np.exp(min(t, 700.0))),
            f"precision ~ Gamma(shape {a:g}, rate {b:g})",
        )
    if kind in ("pc", "exponential"):
        if kind == "exponential":
            lam, text = args[0], f"sd ~ Exponential({args[0]:.4g})"
        else:
            u, a = args
            if a >= 1.0:
                raise MethodIncompatibility(
                    f"{what}: ('pc', u, a) needs a probability a < 1; got {a:g}."
                )
            lam = -np.log(a) / u
            text = f"sd ~ Exponential({lam:.4g}), P(sd > {u:g}) = {a:g}"
        # sd ~ Exp(lam); log tau = -2 log sd, Jacobian sd / 2
        return (
            lambda t: float(
                np.log(lam / 2.0) - 0.5 * t - lam * np.exp(min(-0.5 * t, 700.0))
            ),
            text,
        )
    s = args[0]
    if kind == "half_cauchy":
        return (
            lambda t: float(
                np.log(1.0 / (np.pi * s))
                - 0.5 * t
                - np.logaddexp(0.0, -t - 2.0 * np.log(s))
            ),
            f"sd ~ half-Cauchy({s:g})",
        )
    return (
        lambda t: float(
            0.5 * np.log(2.0 / np.pi)
            - np.log(2.0 * s)
            - 0.5 * t
            - 0.5 * np.exp(min(-t, 700.0)) / s**2
        ),
        f"sd ~ half-normal({s:g})",
    )


def log_precision(name: str, prior: Any, what: str, start: float = 2.0) -> Hyper:
    f, text = precision_prior(prior, what)
    return Hyper(name, f, lambda t: np.exp(np.asarray(t, dtype=float)), start, text)


# --------------------------------------------------------------- likelihoods


class Likelihood:
    """Log density of ``y`` given ``eta`` and its first three derivatives in
    ``eta``; ``use`` is zero for a row without an outcome."""

    name = ""
    gaussian = False

    def __init__(self, y: np.ndarray, use: Optional[np.ndarray] = None) -> None:
        self.use = np.ones(y.size) if use is None else np.asarray(use, dtype=float)
        self.y = np.where(self.use > 0, y, 0.0)
        self.hypers: List[Hyper] = []

    def logp(self, eta: np.ndarray, t: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def derivs(
        self, eta: np.ndarray, t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def mean(self, eta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def start_eta(self) -> np.ndarray:
        return np.zeros(self.y.size)


class GaussianLik(Likelihood):
    name, gaussian = "gaussian", True

    def __init__(
        self,
        y: np.ndarray,
        use: Optional[np.ndarray] = None,
        prior: Any = ("gamma", 1.0, 5e-5),
        weights: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(y, use)
        self.w = self.use if weights is None else self.use * weights
        live = self.use > 0
        self._logw = float(np.log(self.w[live]).sum())
        var = float(np.var(self.y[live]))
        start = -np.log(max(var, 1e-300)) + 1.0
        self.hypers = [log_precision("precision", prior, "residual", start=start)]

    def logp(self, eta: np.ndarray, t: np.ndarray) -> np.ndarray:
        tau = np.exp(t[0])
        with np.errstate(divide="ignore"):
            lw = np.where(self.w > 0, np.log(np.where(self.w > 0, self.w, 1.0)), 0.0)
        return np.asarray(
            self.use * 0.5 * (t[0] + lw - _LOG_2PI)
            - 0.5 * tau * self.w * (self.y - eta) ** 2
        )

    def derivs(
        self, eta: np.ndarray, t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tw = np.exp(t[0]) * self.w
        return tw * (self.y - eta), -tw, np.zeros_like(eta)

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return eta


class BinomialLik(Likelihood):
    name = "binomial"

    def __init__(
        self, y: np.ndarray, trials: np.ndarray, use: Optional[np.ndarray] = None
    ) -> None:
        super().__init__(y, use)
        self.n = np.asarray(trials, dtype=float) * self.use
        self._c = (
            special.gammaln(self.n + 1.0)
            - special.gammaln(self.y + 1.0)
            - special.gammaln(self.n - self.y + 1.0)
        )

    def logp(self, eta: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.asarray(self._c + self.y * eta - self.n * np.logaddexp(0.0, eta))

    def derivs(
        self, eta: np.ndarray, t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = special.expit(eta)
        v = self.n * p * special.expit(-eta)
        return self.y - self.n * p, -v, -v * (1.0 - 2.0 * p)

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.asarray(special.expit(eta))


class PoissonLik(Likelihood):
    """``y ~ Poisson(exposure * exp(eta))``."""

    name = "poisson"

    def __init__(
        self, y: np.ndarray, exposure: np.ndarray, use: Optional[np.ndarray] = None
    ) -> None:
        super().__init__(y, use)
        self.e = np.asarray(exposure, dtype=float) * self.use
        live = self.use > 0
        self._c = np.where(
            live,
            special.xlogy(self.y, np.where(live, self.e, 1.0))
            - special.gammaln(self.y + 1.0),
            0.0,
        )

    def logp(self, eta: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.asarray(self._c + self.y * eta - self.e * np.exp(eta))

    def derivs(
        self, eta: np.ndarray, t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = self.e * np.exp(eta)
        return self.y - mu, -mu, -mu

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(eta))

    def start_eta(self) -> np.ndarray:
        return np.full(
            self.y.size, np.log(max(self.y.sum(), 0.5) / max(self.e.sum(), 1e-300))
        )


class NegBinLik(Likelihood):
    """NB2: mean ``exposure exp(eta)``, variance ``mu + mu^2 / size``."""

    name = "nbinomial"

    def __init__(
        self,
        y: np.ndarray,
        exposure: np.ndarray,
        use: Optional[np.ndarray] = None,
        prior: Any = ("gamma", 1.0, 0.1),
    ) -> None:
        super().__init__(y, use)
        self.loge = np.log(np.where(self.use > 0, exposure, 1.0))
        f, text = precision_prior(prior, "size")
        self.hypers = [
            Hyper(
                "size",
                f,
                lambda t: np.exp(np.asarray(t, dtype=float)),
                1.0,
                text.replace("precision", "size"),
            )
        ]

    def logp(self, eta: np.ndarray, t: np.ndarray) -> np.ndarray:
        s, y = np.exp(t[0]), self.y
        lm = eta + self.loge
        # log(s + mu) on the log scale
        lsm = np.logaddexp(t[0], lm)
        return np.asarray(
            self.use
            * (
                special.gammaln(y + s)
                - special.gammaln(s)
                - special.gammaln(y + 1.0)
                + s * (t[0] - lsm)
                + y * (lm - lsm)
            )
        )

    def derivs(
        self, eta: np.ndarray, t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = np.exp(t[0])
        q = special.expit(eta + self.loge - t[0])  # mu / (s + mu)
        a = self.use * (self.y + s)
        v = a * q * (1.0 - q)
        return self.use * self.y - a * q, -v, -v * (1.0 - 2.0 * q)

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(eta))

    def start_eta(self) -> np.ndarray:
        e = np.exp(self.loge) * self.use
        return np.full(
            self.y.size, np.log(max(self.y.sum(), 0.5) / max(e.sum(), 1e-300))
        )


class WeibullLik(Likelihood):
    """Proportional-hazards Weibull with hazard ``v t^(v-1) exp(eta)`` for an
    interval ``(entry, exit]`` with event indicator ``y``. Given the shape it
    is a Poisson kernel with exposure ``exit^v - entry^v``."""

    name = "weibull"

    def __init__(
        self,
        event: np.ndarray,
        entry: np.ndarray,
        exit_: np.ndarray,
        shape: Optional[Hyper],
    ) -> None:
        super().__init__(event)
        self.lt1 = np.log(exit_)
        with np.errstate(divide="ignore"):
            self.lt0 = np.log(entry)
        self.hypers = [] if shape is None else [shape]

    def _cum(self, t: np.ndarray) -> Tuple[float, np.ndarray]:
        lv = float(t[0]) if self.hypers else 0.0
        v = np.exp(lv)
        return lv, np.exp(v * self.lt1) - np.exp(v * self.lt0)

    def logp(self, eta: np.ndarray, t: np.ndarray) -> np.ndarray:
        lv, c = self._cum(t)
        return np.asarray(
            self.y * (eta + lv + (np.exp(lv) - 1.0) * self.lt1) - c * np.exp(eta)
        )

    def derivs(
        self, eta: np.ndarray, t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = self._cum(t)[1] * np.exp(eta)
        return self.y - mu, -mu, -mu

    def mean(self, eta: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(eta))

    def start_eta(self) -> np.ndarray:
        total = (np.exp(self.lt1) - np.exp(self.lt0)).sum()
        return np.full(self.y.size, np.log(max(self.y.sum(), 0.5) / total))


__all__ = [
    "Hyper",
    "log_precision",
    "precision_prior",
    "Likelihood",
    "GaussianLik",
    "BinomialLik",
    "PoissonLik",
    "NegBinLik",
    "WeibullLik",
]
