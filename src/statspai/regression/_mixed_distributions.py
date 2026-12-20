"""Distributions of the random coefficients of ``sp.mixlogit``.

A random coefficient is ``T(v)`` with ``v = m + s z`` (or ``v = m + (L z)_k``
for a member of the correlated set) and ``z`` standard normal:

===================  ==========================================
``normal``           ``v``
``lognormal``        ``exp(v)``
``censored_normal``  ``max(0, v)``: a mass at zero
``truncated_normal`` ``v`` given ``v > 0``
``johnson_sb``       ``1 / (1 + exp(-v))``, on (0, 1)
``zero_mean_normal`` ``v`` with ``m = 0``: an error component
``triangular``       ``m + s t``, ``t`` triangular on [-1, 1]
``uniform``          ``m + s (2u - 1)``
===================  ==========================================

The last two are not transformations of a normal, so they cannot belong to
the correlated set.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy import special

from ..exceptions import MethodIncompatibility

__all__ = [
    "DISTRIBUTIONS",
    "NORMAL_BASED",
    "RandomCoefficients",
    "draw_coefficient",
]

NORMAL_BASED = (
    "normal",
    "lognormal",
    "censored_normal",
    "truncated_normal",
    "johnson_sb",
    "zero_mean_normal",
)
DISTRIBUTIONS = NORMAL_BASED + ("triangular", "uniform")

_ALIASES = {
    "n": "normal",
    "ln": "lognormal",
    "cn": "censored_normal",
    "tn": "truncated_normal",
    "sb": "johnson_sb",
    "s_b": "johnson_sb",
    "t": "triangular",
    "u": "uniform",
    "error_component": "zero_mean_normal",
}


def canonical_distribution(name: str) -> str:
    """The name used here for an R ``mlogit`` / ``gmnl`` code such as ``'cn'``."""
    key = str(name).lower()
    return _ALIASES.get(key, key)


def _phi(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi))


def draw_coefficient(
    dist: str,
    m: float,
    s: float,
    z: np.ndarray,
    positive: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``beta`` and its derivatives with respect to ``m``, ``s`` and ``z``.

    ``z`` is standard normal and ``s >= 0``. ``positive`` fixes which draws
    of a censored normal count as positive; the Hessian is taken with that
    set held, because the simulated likelihood has a kink at every draw that
    enters or leaves it.
    """
    if dist == "triangular":
        u = special.ndtr(z)
        low = u < 0.5
        t = np.where(
            low, -1.0 + np.sqrt(2.0 * u), 1.0 - np.sqrt(2.0 * special.ndtr(-z))
        )
        root = np.where(low, 1.0 + t, 1.0 - t)
        return m + s * t, np.ones_like(z), t, s * _phi(z) / root
    if dist == "uniform":
        t = 2.0 * special.ndtr(z) - 1.0
        return m + s * t, np.ones_like(z), t, 2.0 * s * _phi(z)
    if dist == "truncated_normal":
        # upper tail: q = -Phi^{-1}((1 - u) Phi(m / s)) keeps its accuracy
        # when m / s is far below zero
        if s <= 0:
            beta = np.full_like(z, max(m, 0.0))
            return beta, np.ones_like(z), np.zeros_like(z), np.zeros_like(z)
        c = m / s
        log_tail = special.log_ndtr(-z) + special.log_ndtr(c)
        q = -special.ndtri(np.exp(np.maximum(log_tail, -700.0)))
        # d q / d c = -(1-u) phi(c) / phi(q);  d q / d z = phi(z) Phi(c) / phi(q)
        dq_dc = -np.exp(special.log_ndtr(-z) - 0.5 * c * c + 0.5 * q * q)
        dq_dz = np.exp(special.log_ndtr(c) - 0.5 * z * z + 0.5 * q * q)
        return m + s * q, 1.0 + dq_dc, q - c * dq_dc, s * dq_dz
    v = m + s * z
    if dist in ("normal", "zero_mean_normal"):
        beta, slope = v, np.ones_like(v)
    elif dist == "lognormal":
        beta = np.exp(v)
        slope = beta
    elif dist == "censored_normal":
        slope = (v > 0 if positive is None else positive).astype(float)
        beta = slope * v
    elif dist == "johnson_sb":
        beta = special.expit(v)
        slope = beta * special.expit(-v)
    else:  # pragma: no cover - validated by the caller
        raise MethodIncompatibility(f"mixlogit: distribution {dist!r} is not available")
    return beta, slope, slope * z, slope * s


class RandomCoefficients(NamedTuple):
    """Layout of ``theta_r = [means | Cholesky entries | standard deviations]``."""

    names: List[str]
    dists: List[str]
    group: List[int]  #: positions of the correlated coefficients

    @classmethod
    def build(
        cls, names: Sequence[str], dists: Dict[str, str], correlated: Sequence[str]
    ) -> "RandomCoefficients":
        names = list(names)
        return cls(
            names,
            [dists.get(n, "normal") for n in names],
            [k for k, n in enumerate(names) if n in set(correlated)],
        )

    @property
    def with_mean(self) -> List[int]:
        return [k for k, d in enumerate(self.dists) if d != "zero_mean_normal"]

    @property
    def alone(self) -> List[int]:
        return [k for k in range(len(self.names)) if k not in self.group]

    @property
    def lower(self) -> List[Tuple[int, int]]:
        """Entries of the Cholesky factor, row by row."""
        return [(a, b) for a in range(len(self.group)) for b in range(a + 1)]

    def param_names(self) -> List[str]:
        return (
            [f"mean_{self.names[k]}" for k in self.with_mean]
            + [f"L[{a},{b}]" for a, b in self.lower]
            + [f"sd_{self.names[k]}" for k in self.alone]
        )

    def start(self) -> np.ndarray:
        parts = [
            np.zeros(len(self.with_mean)),
            np.array([1.0 if a == b else 0.0 for a, b in self.lower]),
            np.ones(len(self.alone)),
        ]
        return np.asarray(np.concatenate(parts))

    def unit_change(self, scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(factor, shift)`` with ``theta = factor * theta' + shift``.

        ``theta'`` belongs to the covariates divided by ``scale`` and
        ``theta`` to the covariates as they were given. The coefficient of
        ``x / c`` is ``c`` times that of ``x``: a factor on the mean and the
        scales of every distribution that is linear in them, a shift of
        ``log c`` in the mean of a log-normal.
        """
        c = np.asarray(scale, dtype=float)
        log = np.array([d == "lognormal" for d in self.dists])
        linear = np.where(log, 1.0, 1.0 / c)
        factor = np.concatenate(
            [
                linear[self.with_mean],
                np.array([linear[self.group[a]] for a, _ in self.lower]),
                linear[self.alone],
            ]
        )
        shift = np.zeros(len(factor))
        shift[: len(self.with_mean)] = np.where(log, -np.log(c), 0.0)[self.with_mean]
        return np.asarray(factor, dtype=float), shift

    def scale_positions(self) -> np.ndarray:
        """Entries whose sign is not identified: diagonals and sds."""
        offset = len(self.with_mean)
        diag = [offset + i for i, (a, b) in enumerate(self.lower) if a == b]
        offset += len(self.lower)
        return np.asarray(diag + [offset + i for i in range(len(self.alone))], int)

    def evaluate(
        self,
        theta: np.ndarray,
        z: np.ndarray,
        jacobian: bool = True,
        positive: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[List[Tuple[int, np.ndarray]]]]:
        """``beta`` (people, draws, coefficients) and, per parameter, the
        coefficient it moves and the derivative (people, draws).
        ``positive``: see :func:`draw_coefficient`."""
        held = [
            None if positive is None else positive[..., k] for k in range(z.shape[2])
        ]
        K = len(self.names)
        mean = np.zeros(K)
        mean[self.with_mean] = theta[: len(self.with_mean)]
        at = len(self.with_mean)
        g = len(self.group)
        L = np.zeros((g, g))
        for i, (a, b) in enumerate(self.lower):
            L[a, b] = theta[at + i]
        sign = np.where(np.diag(L) < 0, -1.0, 1.0) if g else np.ones(0)
        L[np.arange(g), np.arange(g)] *= sign
        beta = np.empty_like(z)
        d_mean: Dict[int, np.ndarray] = {}
        d_lower: Dict[Tuple[int, int], np.ndarray] = {}
        d_sd: Dict[int, np.ndarray] = {}
        for a, k in enumerate(self.group):
            row = L[a, : a + 1]
            s = float(np.sqrt(row @ row))
            zg = z[..., self.group[: a + 1]]
            zk = (zg @ row) / s if s > 0 else np.zeros(z.shape[:2])
            beta[..., k], dm, ds, dz = draw_coefficient(
                self.dists[k], mean[k], s, zk, held[k]
            )
            d_mean[k] = dm
            if jacobian:
                for b in range(a + 1):
                    if s > 0:
                        part = ds * row[b] / s
                        part = part + dz * (zg[..., b] / s - zk * row[b] / s**2)
                    else:
                        part = dm * zg[..., b]
                    d_lower[(a, b)] = part * (sign[a] if a == b else 1.0)
        at += len(self.lower)
        for i, k in enumerate(self.alone):
            sd = float(theta[at + i])
            beta[..., k], dm, ds, _ = draw_coefficient(
                self.dists[k], mean[k], abs(sd), z[..., k], held[k]
            )
            d_mean[k] = dm
            d_sd[k] = ds * (-1.0 if sd < 0 else 1.0)
        if not jacobian:
            return beta, None
        parts = [(k, d_mean[k]) for k in self.with_mean]
        parts += [(self.group[a], d_lower[(a, b)]) for a, b in self.lower]
        parts += [(k, d_sd[k]) for k in self.alone]
        return beta, parts
