"""How a count is observed: whole, truncated, censored, inflated or heaped.

:class:`Observation` joins a distribution of :mod:`._count_pmf` with one
observation mechanism. The index list it works on is

    [x'b, ancillary parameters..., z'g of the structural zero or one index
     per heap]

and the offset is already inside the first one. Everything is elementwise
and complex-safe.

Mechanisms
----------
``truncate=(ll, ul)``
    ``y`` is in the sample only if ``ll < y < ul``: ``ln f(y) - ln Pr(ll < Y
    < ul)``.
``censor=(ll, ul)``
    ``y <= ll`` contributes ``Pr(Y <= ll)`` and ``y >= ul`` contributes
    ``Pr(Y >= ul)``; limits may differ across observations.
``inflate``
    a structural zero with probability ``p(z'g)``.
``heap``, ``method='rescaled'``
    with probability ``w_j`` the respondent counts in units of ``h_j``: a
    reported ``y`` that is a multiple of ``h_j`` then has the probability of
    ``y / h_j`` under mean ``mu / h_j``; the ``w_j`` are multinomial-logit
    (the exact report is the base).
``heap``, ``method='interval'``
    a reported positive multiple of ``h_j`` stands for any true count within
    the half-width ``D`` of it, with the triangular weights ``(D + 1 - |d|) /
    (D + 1)^2`` at distance ``d``; ``'interval_uniform'`` gives each of them
    ``1 / (2 D + 1)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import special

from ._count_pmf import CountDist

__all__ = ["Observation", "INFLATE_LINKS"]


def _log_inv_logit(z: Any) -> Tuple[Any, Any]:
    """``(ln p, ln(1 - p))`` of the logit."""
    pos = np.real(z) > 0
    e = np.exp(np.where(pos, -z, z))
    soft = np.log1p(np.real(e)) if not np.iscomplexobj(z) else np.log(1.0 + e)
    return np.where(pos, -soft, z - soft), np.where(pos, -z - soft, -soft)


def _log_inv_probit(z: Any) -> Tuple[Any, Any]:
    return special.log_ndtr(z), special.log_ndtr(-z)


def _log_inv_cloglog(z: Any) -> Tuple[Any, Any]:
    e = np.exp(z)
    return np.log(-np.expm1(-e)), -e


def _log_inv_loglog(z: Any) -> Tuple[Any, Any]:
    e = np.exp(-z)
    return -e, np.log(-np.expm1(-e))


#: ``inflate_link`` -> ``z -> (ln p, ln(1 - p))``
INFLATE_LINKS: Dict[str, Callable[[Any], Tuple[Any, Any]]] = {
    "logit": _log_inv_logit,
    "probit": _log_inv_probit,
    "cloglog": _log_inv_cloglog,
    "loglog": _log_inv_loglog,
}

#: longest sum taken for a tail probability computed term by term
_TAIL_TERMS = 4000


@dataclass
class Observation:
    """A distribution and the mechanism its draws are observed through."""

    dist: CountDist
    truncate: Optional[Tuple[Optional[int], Optional[int]]] = None
    censor: Optional[Tuple[Any, Any]] = None
    inflate_link: Optional[str] = None
    heap: Sequence[int] = field(default_factory=tuple)
    heap_method: str = "rescaled"
    heap_width: Sequence[int] = field(default_factory=tuple)

    # -- pieces ------------------------------------------------------------
    @property
    def n_anc(self) -> int:
        return len(self.dist.anc)

    def split(self, etas: Sequence[Any]) -> Tuple[Any, List[Any], List[Any]]:
        """``(mu, ancillary, remaining indices)``."""
        a = self.n_anc
        return np.exp(etas[0]), list(etas[1 : 1 + a]), list(etas[1 + a :])

    def pmf(self, k: Any, mu: Any, anc: Sequence[Any]) -> Any:
        return np.exp(self.dist.log_pmf(np.asarray(k, dtype=float), mu, anc))

    def cdf(self, k: Any, mu: Any, anc: Sequence[Any]) -> Any:
        """``Pr(Y <= k)`` summed from zero; ``k`` may differ across rows."""
        k = np.broadcast_to(np.asarray(k, dtype=float), np.shape(mu))
        out = np.zeros(np.shape(mu), dtype=np.result_type(mu, *anc, float))
        top = int(k.max()) if k.size and k.max() >= 0 else -1
        for j in range(top + 1):
            live = k >= j
            out = out + np.where(live, self.pmf(j, mu, anc), 0.0)
        return out

    def sf(self, k: Any, mu: Any, anc: Sequence[Any]) -> Any:
        """``Pr(Y > k)``: the complement of the sum, or the upper sum where
        the complement would cancel."""
        low = self.cdf(k, mu, anc)
        out = 1.0 - low
        thin = np.real(out) < 1e-6
        if np.any(thin):
            kk = np.broadcast_to(np.asarray(k, dtype=float), np.shape(mu))
            idx = np.flatnonzero(thin)
            m = np.asarray(mu)[idx]
            a = [np.broadcast_to(np.asarray(v), np.shape(mu))[idx] for v in anc]
            start, s = kk[idx] + 1.0, 0.0
            for j in range(_TAIL_TERMS):
                term = self.pmf(start + j, m, a)
                s = s + term
                if np.all(np.real(term) <= 1e-17 * np.real(s)):
                    break
            out = np.asarray(out).copy()
            out[idx] = s
        return out

    def log_inside(self, mu: Any, anc: Sequence[Any]) -> Any:
        """``ln Pr(ll < Y < ul)`` of the truncated sample."""
        lo, hi = self.truncate or (None, None)
        if hi is None:
            if lo is None:
                return np.zeros(np.shape(mu))
            if lo == 0:
                return _log1mexp(self.dist.log_pmf(0.0, mu, anc))
            return np.log(self.sf(float(lo), mu, anc))
        first = 0 if lo is None else lo + 1
        return np.log(sum(self.pmf(j, mu, anc) for j in range(first, hi)))

    # -- the likelihood ------------------------------------------------------
    def log_lik(self, y: np.ndarray, etas: Sequence[Any]) -> Any:
        """Log-likelihood contribution of every observation."""
        mu, anc, rest = self.split(etas)
        if self.heap:
            return self._log_heaped(y, mu, anc, rest)
        base = self.dist.log_pmf(y, mu, anc)
        if self.truncate is not None:
            return base - self.log_inside(mu, anc)
        if self.censor is not None:
            return self._log_censored(y, mu, anc, base)
        if self.inflate_link is not None:
            lp, lq = INFLATE_LINKS[self.inflate_link](rest[0])
            zero = _logaddexp(lp, lq + base)
            return np.where(y == 0, zero, lq + base)
        return base

    def _log_censored(self, y: np.ndarray, mu: Any, anc: Any, base: Any) -> Any:
        lo, hi = self.censor or (None, None)
        out = base
        if lo is not None:
            lim = np.broadcast_to(np.asarray(lo, dtype=float), y.shape)
            hit = np.isfinite(lim) & (y <= lim)
            if hit.any():
                out = _put(out, hit, np.log(self.cdf(lim[hit], *_take(mu, anc, hit))))
        if hi is not None:
            lim = np.broadcast_to(np.asarray(hi, dtype=float), y.shape)
            hit = np.isfinite(lim) & (y >= lim)
            if hit.any():
                args = _take(mu, anc, hit)
                out = _put(out, hit, np.log(self.sf(lim[hit] - 1.0, *args)))
        return out

    def heap_weights(self, rest: Sequence[Any]) -> List[Any]:
        """Multinomial-logit probabilities: exact report, then each heap."""
        top = np.maximum.reduce(
            [np.zeros(np.shape(rest[0]))] + [np.real(v) for v in rest]
        )
        e = [np.exp(-top)] + [np.exp(v - top) for v in rest]
        total = sum(e)
        return [v / total for v in e]

    def _log_heaped(self, y: np.ndarray, mu: Any, anc: Any, rest: Any) -> Any:
        if self.heap_method == "rescaled":
            w = self.heap_weights(rest)
            p = w[0] * self.pmf(y, mu, anc)
            for h, wj in zip(self.heap, w[1:]):
                on = np.mod(y, h) == 0
                p = p + np.where(
                    on, wj * self.pmf(np.where(on, y / h, 0), mu / h, anc), 0
                )
            return np.log(p)
        half = np.zeros(y.shape)
        for h, d in zip(self.heap, self.heap_width):
            # a reported zero is an exact zero
            on = (np.mod(y, h) == 0) & (y > 0)
            half = np.where(on, np.maximum(half, d), half)
        p = np.zeros(y.shape, dtype=np.result_type(mu, *anc, float))
        top = int(half.max()) if half.size else 0
        for d in range(-top, top + 1):
            live = np.abs(d) <= half
            if self.heap_method == "interval":
                wt = (half + 1.0 - abs(d)) / (half + 1.0) ** 2
            else:
                wt = 1.0 / (2.0 * half + 1.0)
            at = np.where(live, np.maximum(y + d, 0), 0)
            p = p + np.where(live, wt * self.pmf(at, mu, anc), 0)
        return np.log(p)

    # -- predictions -----------------------------------------------------------
    def statistic(self, name: str, a: int, b: float, etas: Sequence[Any]) -> Any:
        """``n``, ``ir`` (both without the offset's role: the caller sets
        it), ``xb``, ``pr``, ``cm``, ``cpr``, ``pzero`` / ``inflate``,
        ``var``; real input."""
        mu, anc, rest = self.split(etas)
        if name == "xb":
            return etas[0]
        stay = 1.0
        if self.inflate_link is not None:
            stay = np.exp(INFLATE_LINKS[self.inflate_link](rest[0])[1])
        if name == "pinfl":
            return 1.0 - stay
        if name in ("n", "ir"):
            return stay * mu
        if name == "mu":
            return mu
        if name == "var":
            v = self.dist.variance(mu, anc)
            return stay * v + stay * (1.0 - stay) * mu**2
        if name == "cm":
            lo, hi = self.truncate or (0, None)
            inside = np.exp(self._log_between(mu, anc, lo, hi))
            first = 0 if lo is None else lo + 1
            if hi is not None:
                return sum(j * self.pmf(j, mu, anc) for j in range(first, hi)) / inside
            below = sum((j * self.pmf(j, mu, anc) for j in range(first)), 0.0)
            return (mu - below) / inside
        p = self._range(mu, anc, a, b)
        if name == "cpr":
            lo, hi = self.truncate or (0, None)
            first = a if lo is None else max(a, lo + 1)
            last = b if hi is None else min(b, hi - 1)
            if last < first:
                return np.zeros(np.shape(mu))
            return self._range(mu, anc, first, last) / np.exp(
                self._log_between(mu, anc, lo, hi)
            )
        return stay * p + ((1.0 - stay) if a == 0 else 0.0)

    def _log_between(self, mu: Any, anc: Any, lo: Any, hi: Any) -> Any:
        return Observation(self.dist, truncate=(lo, hi)).log_inside(mu, anc)

    def _range(self, mu: Any, anc: Any, a: int, b: float) -> Any:
        """``Pr(a <= Y <= b)``."""
        if not np.isfinite(b):
            return np.ones(np.shape(mu)) if a == 0 else self.sf(a - 1.0, mu, anc)
        return sum(self.pmf(j, mu, anc) for j in range(int(a), int(b) + 1))


def _log1mexp(lp: Any) -> Any:
    """``ln(1 - exp(lp))`` for ``lp < 0``, complex-safe."""
    x = np.real(lp)
    with np.errstate(all="ignore"):
        val = np.where(x < -0.693, np.log1p(-np.exp(x)), np.log(-np.expm1(x)))
        if not np.iscomplexobj(lp):
            return val
        return val - 1j * np.imag(lp) / np.expm1(-x)


def _logaddexp(a: Any, b: Any) -> Any:
    top = np.maximum(np.real(a), np.real(b))
    return top + np.log(np.exp(a - top) + np.exp(b - top))


def _take(mu: Any, anc: Any, hit: np.ndarray) -> Tuple[Any, List[Any]]:
    return mu[hit], [np.broadcast_to(v, hit.shape)[hit] for v in anc]


def _put(out: Any, hit: np.ndarray, values: Any) -> Any:
    out = np.array(out, dtype=np.result_type(out, values), copy=True)
    out[hit] = values
    return out
