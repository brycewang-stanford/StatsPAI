"""GLM families and links beyond the fixed lists of ``glm.py``.

``Tweedie`` (``family='tweedie'``), and the family and link a user defines
with ``sp.custom_family`` / ``sp.custom_link``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility
from ._glm_tweedie import tweedie_profile_phi, tweedie_unit_deviance
from .glm import Family, LinkFunction

__all__ = ["CustomFamily", "CustomLink", "Tweedie"]

_S = np.arange(-37, 38) * 0.1
_NODES = 1.0 / (1.0 + np.exp(-np.pi * np.sinh(_S)))
_WEIGHTS = 0.1 * np.pi * np.cosh(_S) * _NODES * (1.0 - _NODES)

Vector = Callable[[np.ndarray], Any]


class Tweedie(Family):
    """Variance ``phi mu^p``; default link log (the canonical one is the
    power ``1 - p``)."""

    name = "tweedie"
    canonical_link = "tweedie_canonical"
    default_link = "log"

    def __init__(self, power: Optional[float] = None) -> None:
        #: None until the fit has estimated it
        self.estimated = power is None
        self.power = 1.5 if power is None else float(power)

    def variance(self, mu: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip(mu, 1e-20, None) ** self.power)

    def deviance_residuals(
        self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray
    ) -> np.ndarray:
        return tweedie_unit_deviance(y, np.clip(mu, 1e-20, None), self.power)

    def log_likelihood(
        self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray, scale: float
    ) -> float:
        """Log-likelihood at its own maximiser ``phi``; NaN outside
        ``1 < p < 2``, where no density is evaluated."""
        if not 1.0 < self.power < 2.0 or not np.all(np.isfinite(mu)):
            return float("nan")
        return tweedie_profile_phi(y, mu, weights, self.power)[1]

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(0.5 * (y + np.mean(y)) + 1e-12)


class CustomFamily(Family):
    """Quasi-likelihood family with the user's variance function."""

    canonical_link = "none"

    def __init__(
        self,
        variance: Vector,
        *,
        deviance: Optional[Callable[[np.ndarray, np.ndarray], Any]],
        bounds: Tuple[float, float],
        dispersion: Any,
        default_link: str,
        name: str,
    ) -> None:
        self.name = name
        self.default_link = default_link
        self.bounds = bounds
        self.estimate_dispersion = dispersion == "pearson"
        self._variance = variance
        self._deviance = deviance
        self._fixed_dispersion = 1.0 if self.estimate_dispersion else float(dispersion)
        #: set by the fit when the quasi-deviance is infinite (an outcome at a
        #: point where the variance is zero): convergence then rests on the
        #: coefficients alone
        self.deviance_exists = True

    def __str__(self) -> str:
        return self.name

    def _call(self, f: Vector, mu: np.ndarray, what: str) -> np.ndarray:
        out = np.asarray(f(mu), dtype=float)
        if out.ndim == 0:
            out = np.full(np.shape(mu), float(out))
        if out.shape != np.shape(mu):
            raise MethodIncompatibility(
                f"custom_family: {what} returned shape {out.shape} for a mean of "
                f"shape {np.shape(mu)}.",
                recovery_hint="Write it with numpy operations on arrays.",
            )
        return out

    def variance(self, mu: np.ndarray) -> np.ndarray:
        return self._call(self._variance, mu, "variance")

    def mean_ok(self, mu: np.ndarray) -> bool:
        lo, hi = self.bounds
        return bool(np.all((mu > lo) & (mu < hi)))

    def deviance_residuals(
        self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray
    ) -> np.ndarray:
        """The quasi-deviance ``2 int_mu^y (y - t) / V(t) dt``, unless the
        user gave a deviance.

        With ``t = y + (mu - y) u`` it is ``2 (mu - y)^2 int_0^1 u / V(t)
        du``, taken by the tanh-sinh rule, which copes with a variance that
        vanishes at either end. The integral is infinite when ``V`` vanishes
        at ``y`` like a square or faster."""
        y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
        if self._deviance is not None:
            return np.asarray(self._deviance(y, mu), dtype=float)
        if not self.deviance_exists:
            return np.full(y.shape, np.nan)
        with np.errstate(all="ignore"):
            at_y = self.variance(y)
            zero = ~(np.isfinite(at_y) & (at_y > 0))
            if zero.any():
                near, far = (
                    u * u / self.variance(y + (mu - y) * u)[zero] for u in (1e-6, 1e-3)
                )
                if not np.all(near < 0.6 * far):
                    self.deviance_exists = False
                    return np.full(y.shape, np.nan)
            total = np.zeros(y.shape)
            for u, wt in zip(_NODES, _WEIGHTS):
                part = wt * u / self.variance(y + (mu - y) * u)
                total += np.where(np.isfinite(part), part, 0.0)
        return np.asarray(2.0 * (mu - y) ** 2 * total)

    def deviance(self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray) -> float:
        live = weights > 0
        d = self.deviance_residuals(y, mu, weights)
        return float(np.sum(weights[live] * d[live]))

    def log_likelihood(
        self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray, scale: float
    ) -> float:
        return float("nan")  # a variance function alone has no likelihood

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        mu = 0.5 * (y + np.mean(y))
        lo, hi = self.bounds
        span = hi - lo if np.isfinite(hi - lo) else 1.0
        return np.asarray(np.clip(mu, lo + 1e-6 * span, hi - 1e-6 * span))

    def dispersion(
        self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray, df_resid: int
    ) -> float:
        if not self.estimate_dispersion:
            return self._fixed_dispersion
        return float(np.sum(weights * (y - mu) ** 2 / self.variance(mu)) / df_resid)


class CustomLink(LinkFunction):
    """``eta = g(mu)`` from the user's functions."""

    def __init__(
        self, link: Vector, inverse: Vector, deriv: Optional[Vector], name: str
    ) -> None:
        self.name = name
        self._link, self._inverse, self._deriv = link, inverse, deriv

    def link(self, mu: np.ndarray) -> np.ndarray:
        return np.asarray(self._link(np.asarray(mu, dtype=float)), dtype=float)

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return np.asarray(self._inverse(np.asarray(eta, dtype=float)), dtype=float)

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.asarray(mu, dtype=float)
        if self._deriv is not None:
            return np.asarray(self._deriv(mu), dtype=float) * np.ones(mu.shape)
        # 1 / (d mu / d eta), differenced in eta where g^{-1} is defined
        eta = self.link(mu)
        h = 1e-5 * np.maximum(1.0, np.abs(eta))

        def central(step: np.ndarray) -> np.ndarray:
            return np.asarray(
                (self.inverse(eta + step) - self.inverse(eta - step)) / (2.0 * step)
            )

        return np.asarray(3.0 / (4.0 * central(0.5 * h) - central(h)))

    def valid_eta(self, eta: np.ndarray) -> bool:
        with np.errstate(all="ignore"):
            return bool(np.all(np.isfinite(self.inverse(eta))))


def tweedie_with_power(family: Family, power: Any) -> Tweedie:
    """The Tweedie family at a known power (``tweedie_power=``)."""
    if not isinstance(family, Tweedie):
        raise MethodIncompatibility(
            f"glm: tweedie_power= is for family='tweedie', not {family.name!r}.",
            recovery_hint="Pass family='tweedie' or drop tweedie_power=.",
        )
    try:
        p = float(power)
    except (TypeError, ValueError):
        p = float("nan")
    if not np.isfinite(p) or 0.0 < p < 1.0:
        raise MethodIncompatibility(
            f"glm: tweedie_power={power!r} is not a Tweedie power; no "
            "distribution has a power between 0 and 1.",
            recovery_hint="Use 1 < p < 2 for an outcome with exact zeros.",
            diagnostics={"tweedie_power": repr(power)},
        )
    return Tweedie(p)
