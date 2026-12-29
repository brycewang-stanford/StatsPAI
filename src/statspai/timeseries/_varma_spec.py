"""Parameterisations of a vector ARMA model.

Each specification is a table of free coefficients of the structural form::

    Phi0 z_t = c + sum_l Phi_l z_{t-l} + Phi0 a_t + sum_l Theta_l a_{t-l}

(times the seasonal factors for a multiplicative model), with ``Phi0`` the
identity except in the Kronecker-index and scalar-component forms. ``a_t`` is
the innovation of the reduced form, the one with covariance ``Sigma``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from ._varma_core import Reduced

__all__ = ["Spec", "plain_spec", "kronecker_spec", "scm_spec"]


class Coef(NamedTuple):
    """One free coefficient: equation, block, lag and variable."""

    eq: int
    kind: str  # cons, ar0, ar, ma, sar, sma
    lag: int
    var: int


@dataclass
class Spec:
    """Free coefficients plus the lag structure of the reduced form."""

    names: List[str]
    coefs: List[Coef]
    p: int = 0
    q: int = 0
    P: int = 0
    Q: int = 0
    s: int = 0
    pivots: Sequence[int] = ()
    form: str = "varma"
    seasonal_first: bool = False
    detail: Any = None
    ar_lags: np.ndarray = field(init=False)
    ma_lags: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.ar_lags = _product_lags(self.p, self.P, self.s)
        self.ma_lags = _product_lags(self.q, self.Q, self.s)
        if not len(self.pivots):
            self.pivots = tuple(range(len(self.names)))

    @property
    def k(self) -> int:
        return len(self.names)

    @property
    def max_lag(self) -> int:
        lags = np.concatenate([self.ar_lags, self.ma_lags, [0]])
        return int(lags.max())

    @property
    def labels(self) -> List[str]:
        """``<equation>:<term>`` for each coefficient. The equation of a
        scalar component is named after its pivot variable."""
        out = []
        for c in self.coefs:
            eq, var = self.names[self.pivots[c.eq]], self.names[c.var]
            lag = c.lag * self.s if c.kind in ("sar", "sma") else c.lag
            term = {
                "cons": "_cons",
                "ar0": f"L0.{var}",
                "ar": f"L{lag}.{var}",
                "ma": f"L{lag}.e.{var}",
                "sar": f"SL{lag}.{var}",
                "sma": f"SL{lag}.e.{var}",
            }[c.kind]
            out.append(f"{eq}:{term}")
        return out

    # ------------------------------------------------------------ mapping
    def structural(self, theta: np.ndarray) -> dict:
        """The coefficient matrices of the structural form."""
        k, dt = self.k, theta.dtype
        out = {
            "cons": np.zeros(k, dtype=dt),
            "ar0": np.zeros((k, k), dtype=dt),
            "ar": np.zeros((self.p, k, k), dtype=dt),
            "ma": np.zeros((self.q, k, k), dtype=dt),
            "sar": np.zeros((self.P, k, k), dtype=dt),
            "sma": np.zeros((self.Q, k, k), dtype=dt),
        }
        out["ar0"][np.arange(k), list(self.pivots)] = 1.0
        for value, c in zip(theta, self.coefs):
            if c.kind == "cons":
                out["cons"][c.eq] = value
            elif c.kind == "ar0":
                out["ar0"][c.eq, c.var] = value
            else:
                out[c.kind][c.lag - 1, c.eq, c.var] = value
        return out

    def reduced(self, theta: np.ndarray) -> Reduced:
        """Reduced form of a coefficient vector (real or complex)."""
        m = self.structural(theta)
        c, ar, ma = m["cons"], m["ar"], m["ma"]
        if self.form != "varma":
            inv = np.linalg.inv(m["ar0"])
            c = inv @ c
            ar = np.einsum("ij,ljm->lim", inv, ar)
            ma = np.einsum("ij,ljm->lim", inv, ma)
        return Reduced(
            c,
            self._product(ar, m["sar"], self.ar_lags, -1.0),
            self.ar_lags,
            self._product(ma, m["sma"], self.ma_lags, 1.0),
            self.ma_lags,
        )

    def _product(
        self, reg: np.ndarray, sea: np.ndarray, lags: np.ndarray, sign: float
    ) -> np.ndarray:
        """Lag matrices of the product of the two factors. ``sign`` is the
        sign of the cross terms: ``(I - A)(I - B) = I - (A + B - AB)`` and
        ``(I + A)(I + B) = I + (A + B + AB)``."""
        if not sea.shape[0]:
            return reg
        k = self.k
        out = np.zeros((lags.size, k, k), dtype=np.result_type(reg, sea))
        where = {int(lag): g for g, lag in enumerate(lags)}
        for i in range(reg.shape[0]):
            out[where[i + 1]] += reg[i]
        for j in range(sea.shape[0]):
            out[where[(j + 1) * self.s]] += sea[j]
            for i in range(reg.shape[0]):
                a, b = (sea[j], reg[i]) if self.seasonal_first else (reg[i], sea[j])
                out[where[(j + 1) * self.s + i + 1]] += sign * a @ b
        return out

    def jacobian(
        self, theta: np.ndarray, basis: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Derivatives of the reduced form along the columns of ``basis``."""
        n = basis.shape[1]
        k = self.k
        dc = np.zeros((n, k))
        dar = np.zeros((n, self.ar_lags.size, k, k))
        dma = np.zeros((n, self.ma_lags.size, k, k))
        h = 1e-30
        for j in range(n):
            red = self.reduced(theta + 1j * h * basis[:, j])
            dc[j], dar[j], dma[j] = red.c.imag / h, red.ar.imag / h, red.ma.imag / h
        return dc, dar, dma

    # ----------------------------------------------------- linear start
    def linear_start(
        self, z: np.ndarray, e: np.ndarray, theta0: np.ndarray, N: np.ndarray
    ) -> Optional[np.ndarray]:
        """Least squares with the innovations replaced by the residuals ``e``
        of a long autoregression (Hannan and Rissanen), under the linear
        restrictions ``theta = theta0 + N phi``. ``None`` if collinear."""
        T, k = z.shape
        m = self.max_lag
        if T - m <= len(self.coefs) // k + 2:
            return None
        y = np.concatenate([z[m:, v] for v in self.pivots])
        n = T - m
        X = np.zeros((n * k, len(self.coefs)))
        for i, c in enumerate(self.coefs):
            rows = slice(c.eq * n, (c.eq + 1) * n)
            lag = c.lag * self.s if c.kind in ("sar", "sma") else c.lag
            if c.kind == "cons":
                X[rows, i] = 1.0
            elif c.kind == "ar0":
                X[rows, i] = -(z[m:, c.var] - e[m:, c.var])
            elif c.kind in ("ar", "sar"):
                X[rows, i] = z[m - lag : T - lag, c.var]
            else:
                X[rows, i] = e[m - lag : T - lag, c.var]
        XN = X @ N
        phi, _, rank, _ = _lstsq(XN, y - X @ theta0, rcond=None)
        return np.asarray(phi) if rank == N.shape[1] else None


def _product_lags(p: int, P: int, s: int) -> np.ndarray:
    lags = set(range(1, p + 1))
    for j in range(1, P + 1):
        lags |= {j * s + i for i in range(p + 1)}
    return np.array(sorted(lags), dtype=np.int64)


def plain_spec(
    names: Sequence[str],
    p: int,
    q: int,
    seasonal: Tuple[int, int, int],
    constant: bool,
    seasonal_first: bool,
) -> Spec:
    """Unrestricted VARMA, or the multiplicative seasonal model."""
    k = len(names)
    P, Q, s = seasonal
    coefs: List[Coef] = []
    for eq in range(k):
        if constant:
            coefs.append(Coef(eq, "cons", 0, 0))
        for kind, order in (("ar", p), ("sar", P), ("ma", q), ("sma", Q)):
            coefs += [
                Coef(eq, kind, lag, var)
                for lag in range(1, order + 1)
                for var in range(k)
            ]
    return Spec(
        list(names), coefs, p=p, q=q, P=P, Q=Q, s=s, seasonal_first=seasonal_first
    )


def kronecker_spec(names: Sequence[str], index: Sequence[int], constant: bool) -> Spec:
    """Echelon form with the given Kronecker indices (Tsay 2014, sec. 4.5).

    With ``p_i`` the index of component ``i`` the row ``i`` has degree
    ``p_i``; ``Phi0`` is unit lower triangular with a free ``(i, j)`` entry
    only where ``p_j > p_i``, and ``Phi_l[i, j]`` is zero for ``l <= p_i -
    p_j``.
    """
    k = len(names)
    idx = [int(v) for v in index]
    if len(idx) != k or min(idx) < 0 or max(idx) < 1:
        raise MethodIncompatibility(
            f"sp.varma: kronecker={list(index)} needs one non-negative index "
            f"per series ({k}), not all zero.",
            recovery_hint="Use the .index of sp.kronecker_index(...).",
        )
    coefs: List[Coef] = []
    for i in range(k):
        if constant:
            coefs.append(Coef(i, "cons", 0, 0))
        coefs += [Coef(i, "ar0", 0, j) for j in range(i) if idx[j] > idx[i]]
        coefs += [
            Coef(i, "ar", lag, j)
            for lag in range(1, idx[i] + 1)
            for j in range(k)
            if lag > idx[i] - idx[j]
        ]
        coefs += [
            Coef(i, "ma", lag, j) for lag in range(1, idx[i] + 1) for j in range(k)
        ]
    m = max(idx)
    return Spec(list(names), coefs, p=m, q=m, form="kronecker", detail=tuple(idx))


def scm_spec(
    names: Sequence[str],
    orders: Sequence[Tuple[int, int]],
    pivots: Sequence[int],
    constant: bool,
) -> Spec:
    """Scalar component models of orders ``(p_i, q_i)`` (Tiao and Tsay 1989;
    Tsay 2014, sec. 4.4).

    Row ``i`` of the transformation has a one at its pivot variable. It can
    be combined with component ``j`` when ``p_j <= p_i`` and ``q_j <= q_i``,
    so the entry at the pivot of ``j`` is set to zero; and when both orders
    of ``i`` exceed those of ``j`` by at least ``m``, the first ``m`` lags of
    the moving average of ``i`` do not load on the pivot of ``j``. ``MTS``
    applies both rules to ``j < i`` only, which leaves two components of the
    same orders with a free rotation.
    """
    k = len(names)
    ords = [(int(a), int(b)) for a, b in orders]
    piv = [int(v) for v in pivots]
    if len(ords) != k or any(min(o) < 0 for o in ords) or max(map(max, ords)) < 1:
        raise MethodIncompatibility(
            f"sp.varma: scm={list(orders)} needs one (p, q) pair per series "
            f"({k}), not all (0, 0).",
            recovery_hint="Use the .orders of sp.scm_order(...).",
        )
    if sorted(piv) != list(range(k)):
        raise MethodIncompatibility(
            "sp.varma: scm_pivots must name each series once, one per " "component.",
            recovery_hint="Pick for each component a series with a clearly "
            "non-zero weight in the transformation of sp.scm_order.",
        )
    coefs: List[Coef] = []
    for i, (pi, qi) in enumerate(ords):
        if constant:
            coefs.append(Coef(i, "cons", 0, 0))
        drop = {piv[i]}
        for j in range(k):
            if j != i and min(pi - ords[j][0], qi - ords[j][1]) >= 0:
                drop.add(piv[j])
        coefs += [Coef(i, "ar0", 0, j) for j in range(k) if j not in drop]
        coefs += [Coef(i, "ar", lag, j) for lag in range(1, pi + 1) for j in range(k)]
        zero = {
            (lag, piv[j])
            for j in range(k)
            if j != i
            for lag in range(1, min(pi - ords[j][0], qi - ords[j][1]) + 1)
        }
        coefs += [
            Coef(i, "ma", lag, j)
            for lag in range(1, qi + 1)
            for j in range(k)
            if (lag, j) not in zero
        ]
    return Spec(
        list(names),
        coefs,
        p=max(o[0] for o in ords),
        q=max(o[1] for o in ords),
        pivots=tuple(piv),
        form="scm",
        detail=tuple(ords),
    )
