"""Joint probability functions of two counts given their index vectors.

A :class:`JointCount` has the index list

    [x1'b1, ancillary of margin 1, x2'b2, ancillary of margin 2, dependence]

with the offsets already inside the two means. ``log_lik`` is elementwise and
complex-safe, so :func:`._index_ml.fit_index_ml` can fit any of them.

Models
------
``common_shock``
    ``Y1 = U1 + V``, ``Y2 = U2 + V`` with independent Poissons of means
    ``exp(x1'b1)``, ``exp(x2'b2)`` and ``l0 = exp(z'g)``: the marginal means
    are ``exp(xk'bk) + l0`` and the covariance is ``l0 > 0``.
``shared_frailty``
    both counts are Poisson given one gamma heterogeneity of mean 1 and
    variance ``alpha`` (Marshall and Olkin): NB2 margins with a common
    ``alpha``, covariance ``alpha mu1 mu2``.
``famoye``
    ``f1(y1) f2(y2) [1 + lambda (exp(-y1) - c1) (exp(-y2) - c2)]`` with
    ``ck = E exp(-Yk)``, so the margins are ``f1`` and ``f2`` whatever
    ``lambda``, which has the sign of the covariance.
``copula``
    the rectangle probability of ``C(F1, F2)`` over ``(y1 - 1, y1] x (y2 - 1,
    y2]`` for the normal, Frank or Clayton (Kimeldorf-Sampson) copula.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import special

from ._count_observe import Observation, _logaddexp
from ._count_pmf import CountDist

__all__ = ["COPULAS", "JointCount", "MODELS"]

MODELS = ("common_shock", "shared_frailty", "famoye", "copula")

#: terms of ``E exp(-Y)``: ``exp(-45)`` is below the double's resolution
_LAPLACE_TERMS = 45

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(40)


def _ndtri(p: Any) -> Any:
    """Normal quantile with a first-order complex part."""
    if not np.iscomplexobj(p):
        return special.ndtri(p)
    x = special.ndtri(np.real(p))
    with np.errstate(all="ignore"):
        slope = np.sqrt(2 * np.pi) * np.exp(0.5 * x * x)
        return x + 1j * np.where(np.isfinite(slope), slope * np.imag(p), 0.0)


def _normal_rect(u: List[Any], v: List[Any], t: Any) -> Any:
    """``P(u0 < U <= u1, v0 < V <= v1)`` of the normal copula, ``rho =
    tanh(t)``: the independent probability plus the integral over the
    correlation of the bivariate density at the four corners."""
    angle = np.arcsin(np.tanh(np.asarray(t)))
    h = [_ndtri(p) for p in u]
    k = [_ndtri(p) for p in v]
    total: Any = 0.0
    for node, wt in zip(_NODES, _WEIGHTS):
        s = 0.5 * angle * (1.0 + node)
        sn, c2 = np.sin(s), np.cos(s) ** 2
        for i in (0, 1):
            for j in (0, 1):
                live = np.isfinite(np.real(h[i])) & np.isfinite(np.real(k[j]))
                a, b = np.where(live, h[i], 0.0), np.where(live, k[j], 0.0)
                e = np.exp(-(a * a + b * b - 2.0 * a * b * sn) / (2.0 * c2))
                total = total + (1.0 if i == j else -1.0) * wt * np.where(live, e, 0.0)
    return (u[1] - u[0]) * (v[1] - v[0]) + total * 0.5 * angle / (2.0 * np.pi)


def _away_from_zero(theta: Any, eps: float = 1e-9) -> Any:
    return np.where(np.abs(np.real(theta)) < eps, theta + eps, theta)


def _frank(u: Any, v: Any, t: Any) -> Any:
    th = _away_from_zero(np.asarray(t))
    return -np.log1p(np.expm1(-th * u) * np.expm1(-th * v) / np.expm1(-th)) / th


def _clayton(u: Any, v: Any, t: Any) -> Any:
    th = _away_from_zero(np.expm1(np.asarray(t)), 1e-8)
    ok = (np.real(u) > 0) & (np.real(v) > 0)
    uu, vv = np.where(ok, u, 1.0), np.where(ok, v, 1.0)
    inner = np.expm1(-th * np.log(uu)) + np.expm1(-th * np.log(vv))
    ok = ok & (np.real(inner) > -1.0)
    return np.where(ok, np.exp(-np.log1p(np.where(ok, inner, 0.0)) / th), 0.0)


def _by_corners(C: Callable[[Any, Any, Any], Any]) -> Callable[..., Any]:
    def rect(u: List[Any], v: List[Any], t: Any) -> Any:
        return C(u[1], v[1], t) - C(u[0], v[1], t) - C(u[1], v[0], t) + C(u[0], v[0], t)

    return rect


#: name -> (rectangle probability, parameter as estimated, natural name,
#: natural function, its derivative)
COPULAS: Dict[str, Tuple[Callable[..., Any], str, str, Any, Any]] = {
    "normal": (
        _normal_rect,
        "atanhrho",
        "rho",
        np.tanh,
        lambda t: 1.0 - np.tanh(t) ** 2,
    ),
    "frank": (_by_corners(_frank), "theta", "theta", lambda t: t, lambda t: 1.0),
    "clayton": (_by_corners(_clayton), "lnthetap1", "theta", np.expm1, np.exp),
}


def _log_positive(p: Any) -> Any:
    ok = np.real(p) > 0
    with np.errstate(all="ignore"):
        return np.where(ok, np.log(np.where(ok, p, 1.0)), -np.inf)


@dataclass
class JointCount:
    """One bivariate model."""

    model: str
    dist1: CountDist
    dist2: CountDist
    copula: str = "normal"
    _memo: Dict[Any, Any] = field(default_factory=dict, repr=False)

    def _once(self, f: Callable[..., Any], e: int, mu: Any, anc: Any, *a: Any) -> Any:
        """``f(margin, ...)``, remembered: a derivative in one index leaves
        the other margin as it was."""
        key = (f.__name__, e, *[np.asarray(v).tobytes() for v in (mu, *anc, *a)])
        if key not in self._memo:
            if len(self._memo) > 8:
                self._memo.clear()
            d = self.dist1 if e == 1 else self.dist2
            self._memo[key] = f(d, mu, anc, *a)
        return self._memo[key]

    @property
    def dependence(self) -> Tuple[str, str, Any, Any]:
        """``(estimated name, natural name, function, derivative)``."""
        if self.model == "common_shock":
            return "lnshock", "shock", np.exp, np.exp
        if self.model == "shared_frailty":
            return "lnalpha", "alpha", np.exp, np.exp
        if self.model == "famoye":
            return "lambda", "lambda", lambda t: t, lambda t: 1.0
        return COPULAS[self.copula][1:]

    def split(self, etas: Sequence[Any]) -> Tuple[Any, Any, Any, Any, Any]:
        """``(mu1, anc1, mu2, anc2, dependence index)``; the ``mu`` are the
        means of the two margins except under ``common_shock``, where they
        are those of the idiosyncratic parts."""
        a = len(self.dist1.anc)
        return (
            np.exp(etas[0]),
            list(etas[1 : 1 + a]),
            np.exp(etas[1 + a]),
            list(etas[2 + a : -1]),
            etas[-1],
        )

    def log_lik(self, y1: np.ndarray, y2: np.ndarray, etas: Sequence[Any]) -> Any:
        m1, a1, m2, a2, t = self.split(etas)
        if self.model == "common_shock":
            return self._log_shock(y1, y2, etas)
        if self.model == "shared_frailty":
            size = np.exp(-np.asarray(t))
            total = y1 + y2
            lg = _loggamma
            return (
                lg(size + total)
                - lg(size)
                - special.gammaln(y1 + 1.0)
                - special.gammaln(y2 + 1.0)
                + y1 * etas[0]
                + y2 * etas[1]
                + size * np.log(size)
                - (size + total) * np.log(size + m1 + m2)
            )
        if self.model == "famoye":
            base = self._once(_log_pmf, 1, m1, a1, y1) + self._once(
                _log_pmf, 2, m2, a2, y2
            )
            c1 = self._once(_laplace, 1, m1, a1)
            c2 = self._once(_laplace, 2, m2, a2)
            tilt = 1.0 + t * (np.exp(-y1) - c1) * (np.exp(-y2) - c2)
            return base + _log_positive(tilt)
        u = self._once(_cdf_pair, 1, m1, a1, y1)
        v = self._once(_cdf_pair, 2, m2, a2, y2)
        return _log_positive(COPULAS[self.copula][0](u, v, t))

    @staticmethod
    def _log_shock(y1: np.ndarray, y2: np.ndarray, etas: Sequence[Any]) -> Any:
        e1, e2, e0 = etas[0], etas[1], etas[-1]
        base = (
            y1 * e1
            + y2 * e2
            - special.gammaln(y1 + 1.0)
            - special.gammaln(y2 + 1.0)
            - np.exp(e1)
            - np.exp(e2)
            - np.exp(e0)
        )
        low = np.minimum(y1, y2)
        step = e0 - e1 - e2
        term: Any = np.zeros(low.shape)
        total: Any = term
        for k in range(1, int(low.max()) + 1 if low.size else 1):
            live = low >= k
            ratio = np.where(live, (y1 - k + 1.0) * (y2 - k + 1.0) / k, 1.0)
            term = term + np.log(ratio) + step
            total = np.where(live, _logaddexp(total, term), total)
        return base + total

    # -- predictions -------------------------------------------------------
    def margins(self, etas: Sequence[Any]) -> Tuple[Any, Any, Any, Any]:
        """Means and variances of the two counts."""
        m1, a1, m2, a2, t = self.split(etas)
        if self.model == "common_shock":
            m1, m2 = m1 + np.exp(t), m2 + np.exp(t)
            return m1, m2, m1, m2
        if self.model == "shared_frailty":
            a = np.exp(t)
            return m1, m2, m1 * (1.0 + a * m1), m2 * (1.0 + a * m2)
        return m1, m2, self.dist1.variance(m1, a1), self.dist2.variance(m2, a2)

    def covariance(self, etas: Sequence[Any]) -> Any:
        """``Cov(Y1, Y2 | x)``."""
        m1, a1, m2, a2, t = self.split(etas)
        if self.model == "common_shock":
            return np.exp(t) * np.ones(np.shape(m1))
        if self.model == "shared_frailty":
            return np.exp(t) * m1 * m2
        if self.model == "famoye":
            d1 = _laplace(self.dist1, m1, a1, 1) - m1 * _laplace(self.dist1, m1, a1)
            d2 = _laplace(self.dist2, m2, a2, 1) - m2 * _laplace(self.dist2, m2, a2)
            return t * d1 * d2
        # Hoeffding: the sum over the grid of H(j, k) - F1(j) F2(k)
        F1, F2 = _cdf_grid(self.dist1, m1, a1), _cdf_grid(self.dist2, m2, a2)
        zero = np.zeros(np.shape(m1))
        rect = COPULAS[self.copula][0]
        total = zero
        for u in F1:
            for v in F2:
                total = total + rect([zero, u], [zero, v], t) - u * v
        return total

    def bounds(self, etas: Sequence[Any]) -> Tuple[float, float]:
        """Values of Famoye's ``lambda`` that keep every probability
        non-negative at every row."""
        m1, a1, m2, a2, _ = self.split(etas)
        c1, c2 = _laplace(self.dist1, m1, a1), _laplace(self.dist2, m2, a2)
        low = np.maximum(c1 * (1.0 - c2), c2 * (1.0 - c1))
        top = np.maximum(c1 * c2, (1.0 - c1) * (1.0 - c2))
        return float(np.max(-1.0 / top)), float(np.min(1.0 / low))


def _loggamma(z: Any) -> Any:
    from ._count_pmf import _lg

    return _lg(z)


def _log_pmf(d: CountDist, mu: Any, anc: Sequence[Any], y: np.ndarray) -> Any:
    return d.log_pmf(y, mu, anc)


def _laplace(d: CountDist, mu: Any, anc: Sequence[Any], power: int = 0) -> Any:
    """``E[Y^power exp(-Y)]``; the sum itself where no closed form is known."""
    if power == 0:
        c = -np.expm1(-1.0)
        if d.name == "poisson":
            return np.exp(-c * mu)
        if d.name in ("nb2", "nb1"):
            a = np.exp(anc[0]) if d.name == "nb2" else np.exp(anc[0]) / mu
            return np.exp(-np.log1p(a * mu * c) / a)
    total: Any = 0.0
    for k in range(power, _LAPLACE_TERMS):
        total = total + k**power * np.exp(d.log_pmf(float(k), mu, anc) - k)
    return total


def _cdf_pair(d: CountDist, mu: Any, anc: Sequence[Any], y: np.ndarray) -> List[Any]:
    """``[F(y - 1), F(y)]``, below 1."""
    ob = Observation(d)
    low = ob.cdf(y - 1.0, mu, anc)
    return [low, low + ob.pmf(y, mu, anc)]


def _cdf_grid(d: CountDist, mu: Any, anc: Sequence[Any]) -> List[np.ndarray]:
    """``F(0), F(1), ...`` until the upper tail is below 1e-9 everywhere
    (at most 400 terms)."""
    out, total = [], np.zeros(np.shape(mu))
    for k in range(400):
        total = np.minimum(total + np.exp(d.log_pmf(float(k), mu, anc)), 1.0)
        out.append(total)
        if np.max(1.0 - total) < 1e-9:
            break
    return out
