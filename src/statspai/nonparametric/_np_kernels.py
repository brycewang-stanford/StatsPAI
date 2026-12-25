"""Kernels for continuous, unordered and ordered variables.

The shared core of the multivariate kernel estimators (``sp.npregress``,
``sp.npdensity``, ``sp.npcdensity`` and the kernel tests).

Continuous kernels are the second-order kernels of ``sp.kdensity`` plus
Stata's ``parzen``. A kernel of order ``r`` = 4, 6 or 8 is ``K(u) P(u^2)``
with the polynomial ``P`` of degree ``r/2 - 1`` fixed by the moment
conditions ``int u^j K P = 0`` for ``0 < j < r`` (the usual higher-order
Gaussian and Epanechnikov kernels, [@li2007nonparametric] section 1.11).

Discrete kernels, for a smoothing parameter ``lam`` and a variable with
``c`` categories:

=====================  ===================  ==============================
name                   same category        otherwise
=====================  ===================  ==============================
``aitchison-aitken``   ``1 - lam``          ``lam / (c - 1)``
``li-racine``          1                    ``lam`` (unordered)
``wang-van-ryzin``     ``1 - lam``          ``(1 - lam) lam^|d| / 2``
``li-racine``          1                    ``lam^|d|`` (ordered)
``racine-li-yan``      ``lam^|d| / sum_z lam^|X - z|`` over the support
=====================  ===================  ==============================

``d`` is the distance between the categories: the difference of the values
of a numeric variable (years 1990 and 1992 are 2 apart whether or not 1991
was observed), the number of positions for labels. At ``lam = 0``
each is an indicator (cells are kept apart); at the upper bound the
variable is smoothed out (no effect), except for ``wang-van-ryzin``; with
``racine-li-yan`` the scale depends on the observation ``X``, so that the
weights of one observation add up to one.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.special import ndtr

from ..exceptions import MethodIncompatibility
from .kdensity import _kernel_fn as _base_kernel

__all__ = [
    "CONTINUOUS_KERNELS",
    "UNORDERED_KERNELS",
    "ORDERED_KERNELS",
    "ContinuousKernel",
    "DiscreteKernel",
    "continuous_kernel",
    "discrete_kernel",
]

_SQRT5 = float(np.sqrt(5.0))
_SQRT_2PI = float(np.sqrt(2.0 * np.pi))

#: name -> break points of the polynomial pieces on [0, support]
_PIECES: Dict[str, Tuple[float, ...]] = {
    "epan": (0.0, _SQRT5),
    "epanechnikov": (0.0, 1.0),
    "uniform": (0.0, 1.0),
    "triangular": (0.0, 1.0),
    "biweight": (0.0, 1.0),
    "triweight": (0.0, 1.0),
    "cosine": (0.0, 1.0),
    "raised_cosine": (0.0, 0.5),
    "parzen": (0.0, 0.5, 1.0),
}

#: Stata's "cosine", for ``sp.npregress`` alone: the other functions follow
#: R ``np``, which has no such kernel to compare with
_STATA_KERNELS = ("raised_cosine",)

CONTINUOUS_KERNELS: Tuple[str, ...] = (
    "gaussian",
    *(k for k in _PIECES if k not in _STATA_KERNELS),
)

#: other spellings (Stata's and R's names)
_ALIASES = {
    "normal": "gaussian",
    "epan2": "epanechnikov",
    "rectangle": "uniform",
    "rectangular": "uniform",
    "triangle": "triangular",
    "quartic": "biweight",
}

UNORDERED_KERNELS: Tuple[str, ...] = ("aitchison-aitken", "li-racine")
ORDERED_KERNELS: Tuple[str, ...] = ("li-racine", "wang-van-ryzin", "racine-li-yan")


def _parzen(u: np.ndarray) -> np.ndarray:
    a = np.abs(u)
    inner = 4.0 / 3.0 - 8.0 * a**2 + 8.0 * a**3
    outer = 8.0 * (1.0 - a) ** 3 / 3.0
    return np.where(a <= 0.5, inner, np.where(a <= 1.0, outer, 0.0))


def _base(u: np.ndarray, name: str) -> np.ndarray:
    return _parzen(u) if name == "parzen" else _base_kernel(u, name)


def _base_deriv(u: np.ndarray, name: str) -> np.ndarray:
    """``K'(u)`` of the second-order kernel (0 at kinks and outside)."""
    if name == "gaussian":
        return np.asarray(-u * np.exp(-0.5 * u * u) / _SQRT_2PI)
    a = np.abs(u)
    c = _PIECES[name][-1]
    if name == "uniform":
        return np.zeros_like(u)
    if name == "epan":
        d = -0.3 * u / _SQRT5
    elif name == "epanechnikov":
        d = -1.5 * u
    elif name == "triangular":
        d = -np.sign(u)
    elif name == "biweight":
        d = -(15.0 / 4.0) * u * (1.0 - u * u)
    elif name == "triweight":
        d = -(105.0 / 16.0) * u * (1.0 - u * u) ** 2
    elif name == "cosine":
        d = -(np.pi**2 / 8.0) * np.sin(0.5 * np.pi * u)
    elif name == "raised_cosine":
        d = -2.0 * np.pi * np.sin(2.0 * np.pi * u)
    else:  # parzen
        d = np.sign(u) * np.where(
            a <= 0.5, -16.0 * a + 24.0 * a * a, -8.0 * (1.0 - a) ** 2
        )
    return np.where(a < c, d, 0.0)


@lru_cache(maxsize=None)
def _gauss_legendre(m: int) -> Tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(m)
    return nodes, weights


def _integrate_pieces(
    f: Callable[[np.ndarray], np.ndarray], cuts: Sequence[float], m: int = 32
) -> float:
    nodes, wts = _gauss_legendre(m)
    total = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        half = 0.5 * (b - a)
        total += half * float(np.sum(wts * f(half * nodes + 0.5 * (a + b))))
    return total


class ContinuousKernel:
    """A symmetric kernel of order 2, 4, 6 or 8 and what the estimators
    need from it: value, derivative, self-convolution and integral."""

    def __init__(self, name: str, order: int) -> None:
        self.name = name
        self.order = order
        self.support: Optional[float] = (
            None if name == "gaussian" else _PIECES[name][-1]
        )
        self.poly = self._moment_polynomial()  # in powers of u^2
        #: ``K(u) -> int K^2`` and ``int u^order K``
        self.roughness = self._even_integral(lambda u: self(u) ** 2)
        self.moment = self._even_integral(lambda u: u**order * self(u))

    @property
    def breaks(self) -> Tuple[float, ...]:
        """Where the kernel is not smooth (empty for the Gaussian)."""
        if self.name == "gaussian":
            return ()
        inner = self.name in ("triangular", "parzen")
        ends = [c for c in _PIECES[self.name] if inner or c == self.support]
        return tuple(sorted({s * c for c in ends for s in (-1.0, 1.0)}))

    # -- construction ----------------------------------------------------
    def _cuts(self) -> Tuple[float, ...]:
        if self.name == "gaussian":
            return tuple(np.linspace(0.0, 14.0, 15))
        return _PIECES[self.name]

    def _even_integral(self, f: Callable[[np.ndarray], np.ndarray]) -> float:
        return 2.0 * _integrate_pieces(f, self._cuts())

    def _moment_polynomial(self) -> np.ndarray:
        m = self.order // 2
        if m == 1:
            return np.ones(1)

        def moment(k: int) -> float:
            return self._even_integral(lambda u: u ** (2 * k) * _base(u, self.name))

        mom = [moment(k) for k in range(2 * m - 1)]
        A = np.array([[mom[i + j] for j in range(m)] for i in range(m)])
        return np.asarray(np.linalg.solve(A, np.eye(m)[0]))

    # -- values ----------------------------------------------------------
    def __call__(self, u: np.ndarray) -> np.ndarray:
        k = _base(u, self.name)
        if self.order > 2:
            k = k * P.polyval(u * u, self.poly)
        return k

    def deriv(self, u: np.ndarray) -> np.ndarray:
        """``K'(u)``."""
        d = _base_deriv(u, self.name)
        if self.order > 2:
            u2 = u * u
            d = d * P.polyval(u2, self.poly) + (
                _base(u, self.name) * 2.0 * u * P.polyval(u2, P.polyder(self.poly))
            )
        return d

    def cdf(self, u: np.ndarray) -> np.ndarray:
        """``int_{-inf}^u K``."""
        u = np.asarray(u, dtype=float)
        if self.name == "gaussian":
            # d/du [phi(u) q(u)] = phi (q' - u q): solve phi (P - 1) for an
            # odd polynomial q
            out = ndtr(u)
            if self.order > 2:
                q = _gaussian_tail_polynomial(self.order)
                out = out + np.exp(-0.5 * u * u) / _SQRT_2PI * P.polyval(u, q)
            return np.asarray(out)
        pieces = self._cdf_pieces()
        a = np.abs(u)
        half = np.full_like(a, 0.5)
        for lo, hi, fit in pieces:
            m = (a >= lo) & (a < hi)
            if m.any():
                half[m] = fit(a[m])
        return np.where(u >= 0, 0.5 + half, 0.5 - half)

    @lru_cache(maxsize=None)
    def _cdf_pieces(self):  # type: ignore[no-untyped-def]
        cuts = _PIECES[self.name]
        out = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            fit = np.polynomial.Chebyshev.interpolate(
                lambda t: self(np.asarray(t)), 24, domain=[a, b]
            )
            anti = fit.integ()
            start = _integrate_pieces(self, [c for c in cuts if c <= a])
            out.append((a, b, anti + (start - float(anti(a)))))
        return tuple(out)

    @lru_cache(maxsize=None)
    def _conv_fit(self):  # type: ignore[no-untyped-def]
        """Polynomials of ``(K*K)(t)``: for the Gaussian one polynomial that
        multiplies ``exp(-t^2/4) / (2 sqrt(pi))``; for a compact kernel a
        Chebyshev fit on each piece of ``[0, 2c]``."""
        if self.name == "gaussian":
            z, wz = np.polynomial.hermite_e.hermegauss(16)
            wz = wz / wz.sum()
            deg = 2 * (self.order - 2)
            t = np.linspace(-3.0, 3.0, deg + 1) if deg else np.zeros(1)
            vals = []
            for ti in t:
                a = 0.5 * ti + z / np.sqrt(2.0)
                b = 0.5 * ti - z / np.sqrt(2.0)
                vals.append(
                    float(
                        np.sum(
                            wz
                            * P.polyval(a * a, self.poly)
                            * P.polyval(b * b, self.poly)
                        )
                    )
                )
            coef = np.linalg.solve(np.vander(t, deg + 1, increasing=True), vals)
            coef[1::2] = 0.0
            return coef
        base = _PIECES[self.name]
        knots = sorted({-v for v in base} | set(base))
        breaks = sorted({round(a + b, 14) for a in knots for b in knots if a + b >= 0})
        out = []
        for a, b in zip(breaks[:-1], breaks[1:]):
            fit = np.polynomial.Chebyshev.interpolate(
                lambda tt: np.array([self._conv_at(float(t), knots) for t in tt]),
                30,
                domain=[a, b],
            )
            out.append((a, b, fit, fit.deriv()))
        return tuple(out)

    def _conv_at(self, t: float, knots: Sequence[float]) -> float:
        c = float(knots[-1])
        lo, hi = t - c, c
        if hi <= lo:
            return 0.0
        inner = {k for k in knots if lo < k < hi} | {
            t - k for k in knots if lo < t - k < hi
        }
        cuts = sorted({lo, hi} | inner)
        return _integrate_pieces(lambda u: self(u) * self(t - u), cuts, 24)

    def conv(self, t: np.ndarray) -> np.ndarray:
        """``(K*K)(t) = int K(u) K(t - u) du``."""
        t = np.abs(np.asarray(t, dtype=float))
        if self.name == "gaussian":
            return np.asarray(
                np.exp(-0.25 * t * t)
                / (2.0 * np.sqrt(np.pi))
                * P.polyval(t, self._conv_fit())
            )
        out = np.zeros_like(t)
        for a, b, fit, _ in self._conv_fit():
            m = (t >= a) & (t < b)
            if m.any():
                out[m] = fit(t[m])
        return out

    def conv_deriv(self, t: np.ndarray) -> np.ndarray:
        """Derivative of :meth:`conv`."""
        t = np.asarray(t, dtype=float)
        if self.name == "gaussian":
            c = self._conv_fit()
            e = np.exp(-0.25 * t * t) / (2.0 * np.sqrt(np.pi))
            d = -0.5 * t * P.polyval(t, c)
            if c.size > 1:
                d = d + P.polyval(t, P.polyder(c))
            return np.asarray(e * d)
        a_t = np.abs(t)
        out = np.zeros_like(a_t)
        for a, b, _, der in self._conv_fit():
            m = (a_t >= a) & (a_t < b)
            if m.any():
                out[m] = der(a_t[m])
        return cast(np.ndarray, out * np.sign(t))


@lru_cache(maxsize=None)
def _gaussian_tail_polynomial(order: int) -> np.ndarray:
    """Odd ``q`` with ``d/du [phi q] = phi (P(u^2) - 1)``."""
    kern = continuous_kernel("gaussian", order)
    rhs = np.zeros(2 * kern.poly.size - 1)
    rhs[0::2] = kern.poly
    rhs[0] -= 1.0
    # q' - u q = rhs, solved from the top coefficient down
    q = np.zeros(rhs.size + 1)
    for k in range(rhs.size - 1, 0, -1):
        # coefficient of u^k: (k + 1) q_{k+1} - q_{k-1} = rhs_k
        q[k - 1] = (k + 1) * q[k + 1] - rhs[k]
    return q


@lru_cache(maxsize=None)
def continuous_kernel(
    name: str, order: int = 2, function: str = ""
) -> ContinuousKernel:
    """The kernel called ``name`` (see ``CONTINUOUS_KERNELS``)."""
    pre = f"{function}: " if function else ""
    key = _ALIASES.get(str(name).lower(), str(name).lower())
    known = CONTINUOUS_KERNELS
    if function in ("", "sp.npregress", "npregress"):
        known = (*CONTINUOUS_KERNELS, *_STATA_KERNELS)
    if key not in known:
        raise MethodIncompatibility(
            f"{pre}unknown kernel {name!r}.",
            recovery_hint="Use one of " + ", ".join(known) + ".",
        )
    if order not in (2, 4, 6, 8):
        raise MethodIncompatibility(
            f"{pre}kernel order must be 2, 4, 6 or 8; got {order!r}.",
            recovery_hint="order=2 is the usual (nonnegative) kernel.",
        )
    if function:
        return continuous_kernel(key, int(order))
    return ContinuousKernel(key, int(order))


class DiscreteKernel:
    """Kernel of a categorical variable whose values are coded ``0 ... c-1``.

    ``table(lam)`` is the ``c x c`` matrix of kernel values (row: the point
    of evaluation, column: the observation) and ``dtable(lam)`` its
    derivative in ``lam``. Both are exact, so pairs are looked up and not
    recomputed.
    """

    def __init__(
        self,
        name: str,
        ordered: bool,
        n_cat: int,
        positions: Optional[np.ndarray] = None,
    ) -> None:
        self.name = name
        self.ordered = ordered
        self.c = int(n_cat)
        idx = np.arange(self.c) if positions is None else np.asarray(positions)
        self._dist = np.abs(idx[:, None] - idx[None, :]).astype(float)
        self.upper = 1.0
        if name == "aitchison-aitken":
            self.upper = (self.c - 1.0) / self.c if self.c > 1 else 0.0

    def table(self, lam: float) -> np.ndarray:
        d = self._dist
        same = d == 0
        if self.name == "aitchison-aitken":
            other = lam / (self.c - 1.0) if self.c > 1 else 0.0
            return np.where(same, 1.0 - lam, other)
        if not self.ordered:
            return np.where(same, 1.0, lam)
        pw = np.where(same, 1.0, lam ** np.where(same, 1.0, d))
        if self.name == "li-racine":
            return pw
        if self.name == "wang-van-ryzin":
            return np.where(same, 1.0 - lam, 0.5 * (1.0 - lam) * pw)
        return np.asarray(pw / pw.sum(axis=0, keepdims=True))

    def dtable(self, lam: float) -> np.ndarray:
        d = self._dist
        same = d == 0
        if self.name == "aitchison-aitken":
            return np.where(same, -1.0, 1.0 / (self.c - 1.0) if self.c > 1 else 0.0)
        if not self.ordered:
            return np.where(same, 0.0, 1.0)
        off = np.where(same, 1.0, d)
        pw = np.where(same, 1.0, lam**off)
        dpw = np.where(same, 0.0, off * lam ** (off - 1.0))
        if self.name == "li-racine":
            return dpw
        if self.name == "wang-van-ryzin":
            return np.where(same, -1.0, 0.5 * ((1.0 - lam) * dpw - pw))
        s = pw.sum(axis=0, keepdims=True)
        return np.asarray(dpw / s - pw * dpw.sum(axis=0, keepdims=True) / s**2)

    def density_table(self, lam: float) -> np.ndarray:
        """The kernel as a probability function of the category (column: the
        observation it is centred on).

        ``li-racine`` is scaled to add up to one, over the categories if
        unordered and over all integers, ``(1 - lam) / (1 + lam)``, if
        ordered; ``racine-li-yan`` adds up to one over the categories
        present; ``wang-van-ryzin`` over all integers as it stands.
        """
        return self._density_scale(lam)[0] * self.table(lam)

    def density_dtable(self, lam: float) -> np.ndarray:
        """Derivative of :meth:`density_table` in ``lam``."""
        a, da = self._density_scale(lam)
        return da * self.table(lam) + a * self.dtable(lam)

    def density_conv(self, lam: float) -> Tuple[np.ndarray, np.ndarray]:
        """``sum_z l(z, i) l(z, j)`` and its derivative in ``lam``: the sum
        over the categories, or over all integers for the ordered kernels
        that are probability functions there (closed form, with ``sum_z
        lam^(|z - i| + |z - j|) = lam^d ((1 + lam^2) / (1 - lam^2) + d)``)."""
        if not self.ordered or self.name == "racine-li-yan":
            T, dT = self.density_table(lam), self.density_dtable(lam)
            return np.asarray(T.T @ T), np.asarray(dT.T @ T + T.T @ dT)
        d = self._dist
        same = d == 0
        off = np.where(same, 1.0, d)
        pw = np.where(same, 1.0, lam**off)
        dpw = np.where(same, 0.0, off * lam ** (off - 1.0))
        a, b = 1.0 - lam, 1.0 + lam
        top, dtop = a * (1.0 + lam**2), 2.0 * lam * a - (1.0 + lam**2)
        if self.name == "li-racine":
            A, dA = top / b**3, (dtop * b - 3.0 * top) / b**4
            B, dB = (a / b) ** 2, -4.0 * a / b**3
            g, dg = A + d * B, dA + d * dB
            return pw * g, dpw * g + pw * dg
        # wang-van-ryzin: (1 - lam) / 2 times (lam^d + 1(d = 0))
        A, dA = top / b / 4.0, (dtop * b - top) / b**2 / 4.0
        B, dB = a**2 / 4.0, -a / 2.0
        g, dg = A + (d + 2.0) * B, dA + (d + 2.0) * dB
        return pw * g + same * B, dpw * g + pw * dg + same * dB

    def _density_scale(self, lam: float) -> Tuple[float, float]:
        if self.name != "li-racine":
            return 1.0, 0.0
        if self.ordered:
            return (1.0 - lam) / (1.0 + lam), -2.0 / (1.0 + lam) ** 2
        s = 1.0 + (self.c - 1.0) * lam
        return 1.0 / s, -(self.c - 1.0) / s**2


_DISCRETE_ALIASES = {
    "aitchisonaitken": "aitchison-aitken",
    "liracine": "li-racine",
    "wangvanryzin": "wang-van-ryzin",
    "racineliyan": "racine-li-yan",
}


def discrete_kernel(
    name: str,
    ordered: bool,
    n_cat: int,
    function: str = "sp",
    positions: Optional[np.ndarray] = None,
) -> DiscreteKernel:
    """The discrete kernel called ``name`` for ``n_cat`` categories, at
    ``positions`` on the ordered scale (default ``0, 1, 2, ...``)."""
    key = str(name).lower().replace("_", "-").replace(" ", "-")
    key = _DISCRETE_ALIASES.get(key.replace("-", ""), key)
    allowed = ORDERED_KERNELS if ordered else UNORDERED_KERNELS
    if key not in allowed:
        kind = "ordered" if ordered else "unordered"
        raise MethodIncompatibility(
            f"{function}: unknown kernel {name!r} for {kind} variables.",
            recovery_hint="Use one of " + ", ".join(allowed) + ".",
        )
    return DiscreteKernel(key, ordered, n_cat, positions if ordered else None)


def leave_one_out_products(factors: List[np.ndarray]) -> List[np.ndarray]:
    """``prod_{t != s} factors[t]`` for every ``s`` (without division)."""
    k = len(factors)
    if k == 1:
        return [np.ones_like(factors[0])]
    pre: List[Optional[np.ndarray]] = [None] * k
    run = factors[0]
    for s in range(1, k):
        pre[s] = run
        if s < k - 1:
            run = run * factors[s]
    out: List[np.ndarray] = [factors[0]] * k
    suf = factors[k - 1]
    out[k - 1] = pre[k - 1]  # type: ignore[assignment]
    for s in range(k - 2, -1, -1):
        p = pre[s]
        out[s] = suf if p is None else p * suf
        if s > 0:
            suf = suf * factors[s]
    return out
