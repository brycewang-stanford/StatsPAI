"""Multivariate normal orthant probabilities for two to four dimensions.

``mvn_logcdf(a, R) = log Pr(X_1 <= a_1, ..., X_m <= a_m)`` for standard
normals with one correlation matrix ``R`` per call, vectorised over the rows
of ``a``. It is what the likelihoods of the extended regression models
(:mod:`._erm_core`) need: at most one dimension per discrete equation.

Two dimensions use :func:`._bivariate_normal.binormal_cdf`. Three and four
use Plackett's identity along the segment from independence to ``R``,

    Phi_m(a; R) = prod_i Phi(a_i) + int_0^1 sum_{i<j} r_ij
        phi_2(a_i, a_j; t r_ij) Phi_{m-2}(a_{-ij} | a_i, a_j; t R) dt,

by Gauss-Legendre quadrature after ``t = sin(pi s / 2)``, which clusters the
nodes where a large correlation bends the integrand. Against adaptive
one-dimensional quadrature of an equicorrelated design the error is below
1e-14 in three dimensions up to a correlation of 0.98, and in four below
1e-14 up to 0.9 and 2e-10 at 0.98.

The functions accept a complex-step argument (infinitesimal imaginary parts
in ``a`` or ``R``): the real value is computed in real arithmetic and the
imaginary part from the exact partial derivatives

    d Phi_m / d a_i   = phi(a_i) Phi_{m-1}(a_{-i} | a_i),
    d Phi_m / d r_ij  = phi_2(a_i, a_j; r_ij) Phi_{m-2}(a_{-ij} | a_i, a_j),

so a score is exact whatever the quadrature error of the value, and one
value serves all the partial derivatives at a point (a small cache keeps
the values and the conditional probabilities).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Tuple

import numpy as np
from scipy import special

from ..exceptions import MethodIncompatibility
from ._bivariate_normal import binormal_cdf
from ._complex_special import norm_logcdf


def _rule(nodes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Nodes ``t`` and weights on [0, 1] after ``t = sin(pi s / 2)``."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    s = 0.5 * (x + 1.0)
    return (
        np.sin(0.5 * np.pi * s),
        0.25 * np.pi * w * np.cos(0.5 * np.pi * s),
    )


_RULE = {3: _rule(32), 4: _rule(20)}
#: stands in for plus infinity: ``Phi(38) = 1`` and ``phi(38) = 0`` exactly
INF = 38.0
_CACHE_SIZE = 256
_cache: "OrderedDict[Tuple[int, bytes, bytes], np.ndarray]" = OrderedDict()


def _phi(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi))


def _phi2(h: np.ndarray, k: np.ndarray, r: float) -> np.ndarray:
    q = 1.0 - r * r
    return np.asarray(
        np.exp(-0.5 * (h * h - 2.0 * r * h * k + k * k) / q)
        / (2.0 * np.pi * np.sqrt(q))
    )


def _conditional(
    a: np.ndarray, R: np.ndarray, given: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray]:
    """Standardised limits and correlation of the other coordinates given
    that the coordinates ``given`` sit at their limits."""
    # scalar arithmetic: this runs once per quadrature node and pair
    r = R.tolist()
    rest = [i for i in range(len(r)) if i not in given]
    if len(given) == 1:
        g = given[0]
        B = [[r[g][k] for k in rest]]
        cols = [a[:, k] - r[g][k] * a[:, g] for k in rest]
    else:
        g, h = given
        q = 1.0 - r[g][h] ** 2
        bg = [(r[g][k] - r[g][h] * r[h][k]) / q for k in rest]
        bh = [(r[h][k] - r[g][h] * r[g][k]) / q for k in rest]
        B = [bg, bh]
        cols = [a[:, k] - x * a[:, g] - y * a[:, h] for k, x, y in zip(rest, bg, bh)]
    V = [
        [r[k][o] - sum(b[p] * r[f][o] for b, f in zip(B, given)) for o in rest]
        for p, k in enumerate(rest)
    ]
    sd = [V[p][p] ** 0.5 for p in range(len(rest))]
    out = np.column_stack([c / s for c, s in zip(cols, sd)]) if rest else a[:, []]
    Rc = np.array(
        [[V[p][o] / (sd[p] * sd[o]) for o in range(len(sd))] for p in range(len(sd))]
    )
    return out, Rc.reshape(len(sd), len(sd))


def _value(a: np.ndarray, R: np.ndarray, keep: bool = False) -> np.ndarray:
    """``mvn_cdf`` at real arguments; ``keep`` looks in the cache first."""
    m = a.shape[1]
    if m == 0:
        return np.ones(a.shape[0])
    if m == 1:
        return np.asarray(special.ndtr(a[:, 0]))
    if m > 4:
        raise MethodIncompatibility("mvn_cdf handles at most four dimensions")
    if keep:
        key = (m, a.tobytes(), R.tobytes())
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
        out = _cache[key] = _value(a, R)
        if len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
        return out
    if m == 2:
        out = binormal_cdf(a[:, 0], a[:, 1], float(R[0, 1]))
        return np.asarray(np.maximum(out, 0.0))
    out = np.prod(special.ndtr(a), axis=1)
    eye = np.eye(m)
    pairs = [(i, j) for i in range(m) for j in range(i + 1, m) if R[i, j] != 0.0]
    for t_q, w_q in zip(*_RULE[m]):
        Rt = t_q * R + (1.0 - t_q) * eye
        for i, j in pairs:
            b, Rb = _conditional(a, Rt, (i, j))
            out += w_q * R[i, j] * _phi2(a[:, i], a[:, j], Rt[i, j]) * _value(b, Rb)
    return np.asarray(np.maximum(out, 0.0))


def mvn_cdf(a: Any, R: Any) -> np.ndarray:
    """``Pr(X <= a)`` row by row; ``a`` is ``n x m`` with ``m <= 4`` and ``R``
    an ``m x m`` correlation matrix. Use :data:`INF` for an infinite limit."""
    a, R = np.asarray(a), np.asarray(R)
    ar = np.ascontiguousarray(np.real(a), dtype=float)
    Rr = np.ascontiguousarray(np.real(R), dtype=float)
    val = _value(ar, Rr, keep=True)
    if not (np.iscomplexobj(a) or np.iscomplexobj(R)):
        return val
    d = np.zeros(ar.shape[0])
    m = ar.shape[1]
    if np.iscomplexobj(a):
        for i in range(m):
            da = np.imag(a[:, i])
            if np.any(da):
                b, Rb = _conditional(ar, Rr, (i,))
                d = d + da * _phi(ar[:, i]) * _value(b, Rb, keep=True)
    if np.iscomplexobj(R):
        for i in range(m):
            for j in range(i + 1, m):
                dr = float(np.imag(R[i, j]))
                if dr:
                    b, Rb = _conditional(ar, Rr, (i, j))
                    d = d + dr * _phi2(ar[:, i], ar[:, j], Rr[i, j]) * _value(b, Rb)
    return np.asarray(val + 1j * d)


def mvn_logcdf(a: Any, R: Any) -> np.ndarray:
    """``log mvn_cdf(a, R)``, with full relative accuracy in one dimension."""
    a = np.asarray(a)
    if a.shape[1] == 0:
        return np.zeros(a.shape[0], dtype=a.dtype)
    if a.shape[1] == 1:
        return norm_logcdf(a[:, 0])
    with np.errstate(all="ignore"):
        return np.asarray(np.log(mvn_cdf(a, R)))
