"""Distribution function, quantiles and partial means of a density."""

from __future__ import annotations

from typing import Any, Callable, Tuple

import numpy as np

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


class TabulatedLaw:
    """Integrals of a unimodal density ``pdf`` by Gauss-Legendre panels.

    The panels are equally spaced in ``t`` with ``x = centre + scale
    sinh(t)^3``, which resolves a cusp at ``centre`` as well as slowly
    decaying tails. The lower and upper tails are accumulated from their own
    ends, so small tail probabilities keep their relative accuracy.
    """

    def __init__(
        self, pdf: Callable[[np.ndarray], np.ndarray], centre: float, scale: float
    ) -> None:
        self.pdf, self.centre, self.scale = pdf, float(centre), float(scale)
        lo, hi = self._end(-1.0), self._end(1.0)
        half = 60
        self.edges = np.concatenate(
            [np.linspace(lo, 0.0, half + 1), np.linspace(0.0, hi, half + 1)[1:]]
        )
        mass, first = self._panels(self.edges[:-1], self.edges[1:])
        self.below = np.concatenate([[0.0], np.cumsum(mass)])
        self.above = np.concatenate([np.cumsum(mass[::-1])[::-1], [0.0]])
        self.first_below = np.concatenate([[0.0], np.cumsum(first)])
        self.first_above = np.concatenate([np.cumsum(first[::-1])[::-1], [0.0]])
        self.total = float(mass.sum())

    def _x(self, t: Any) -> Any:
        return self.centre + self.scale * np.sinh(t) ** 3

    def _t(self, x: Any) -> Any:
        return np.arcsinh(
            np.cbrt((np.asarray(x, dtype=float) - self.centre) / self.scale)
        )

    def _end(self, side: float) -> float:
        """Where ``|x| pdf`` has fallen by a factor 1e-25 from its peak."""
        t = side * np.linspace(0.2, 40.0, 400)
        with np.errstate(all="ignore"):
            v = np.nan_to_num(self._integrand(t)[0])
        size = v * np.maximum(np.abs(np.sinh(t)) ** 3, 1.0)
        last = np.flatnonzero(size > 1e-25 * size.max())[-1]
        return float(t[min(last + 1, t.size - 1)])

    def _integrand(self, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = self._x(t)
        slope = 3.0 * self.scale * np.sinh(t) ** 2 * np.cosh(t)
        return self.pdf(x) * slope, x

    def _panels(self, a: Any, b: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Integrals of ``f`` and of ``(x - centre) f`` over ``[a, b]``."""
        a, b = np.atleast_1d(a), np.atleast_1d(b)
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        t = mid[:, None] + half[:, None] * _NODES
        with np.errstate(all="ignore"):
            f, x = self._integrand(t)
        f = np.nan_to_num(f)
        mass = half * (f @ _WEIGHTS)
        return mass, half * ((f * (x - self.centre)) @ _WEIGHTS)

    def _split(self, t: np.ndarray) -> Tuple[np.ndarray, Any, Any]:
        t = np.clip(t, self.edges[0], self.edges[-1])
        k = np.clip(
            np.searchsorted(self.edges, t, side="right") - 1, 0, self.edges.size - 2
        )
        left = self._panels(self.edges[k], t)
        right = self._panels(t, self.edges[k + 1])
        return k, left, right

    def cdf(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        t = self._t(x.reshape(-1))
        k, left, right = self._split(t)
        low = self.below[k] + left[0]
        high = 1.0 - (self.above[k + 1] + right[0])
        out = np.where(t <= 0, low, high)
        return np.asarray(np.asarray(np.clip(out, 0.0, 1.0)).reshape(x.shape))

    def ppf(self, p: Any) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        flat = p.reshape(-1)
        out = np.full(flat.size, np.nan)
        out[flat == 0.0] = -np.inf
        out[flat == 1.0] = np.inf
        todo = np.flatnonzero((flat > 0) & (flat < 1))
        if todo.size == 0:
            return np.asarray(out.reshape(p.shape))
        q = flat[todo]
        split = self.below[self.edges.size // 2]
        lower = q <= split
        # tail probability to match, measured from the nearer end
        goal = np.where(lower, q, 1.0 - q)
        table = np.where(lower[:, None], self.below[None, :], self.above[None, ::-1])
        pos = np.array(
            [np.searchsorted(row, g, side="right") for row, g in zip(table, goal)]
        )
        last = self.edges.size - 1
        pos = np.clip(pos, 1, last)
        a = np.where(lower, self.edges[pos - 1], self.edges[last - pos])
        b = np.where(lower, self.edges[pos], self.edges[last - pos + 1])
        t = 0.5 * (a + b)
        for _ in range(80):
            k, left, right = self._split(t)
            gap = np.where(
                lower,
                self.below[k] + left[0] - goal,
                goal - (self.above[k + 1] + right[0]),
            )
            a, b = np.where(gap > 0, a, t), np.where(gap > 0, t, b)
            slope = self._integrand(t)[0]
            with np.errstate(all="ignore"):
                new = t - gap / slope
            bad = ~((new > a) & (new < b))
            new = np.where(bad, 0.5 * (a + b), new)
            if np.all(np.abs(new - t) <= 1e-14 * np.maximum(np.abs(t), 1e-3)):
                t = new
                break
            t = new
        out[todo] = self._x(t)
        return np.asarray(out.reshape(p.shape))

    def partial_mean(self, q: float, upper: bool) -> float:
        """Mean of the distribution beyond ``q``."""
        t = np.atleast_1d(self._t(q))
        k, left, right = self._split(t)
        if upper:
            mass = self.above[k + 1] + right[0]
            first = self.first_above[k + 1] + right[1]
        else:
            mass = self.below[k] + left[0]
            first = self.first_below[k] + left[1]
        return float(self.centre + first[0] / mass[0])
