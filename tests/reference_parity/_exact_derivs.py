"""Derivatives accurate to rounding, for deciding which side of a gap is numerical.

A test that says "the reference stopped early" or "the reference's Hessian is a
coarse difference" needs derivatives that are neither side's. For a function
written with NumPy operations that accept complex numbers the complex step
gives the gradient to machine precision (no subtraction), and an extrapolated
central difference of that gradient gives the Hessian to about 1e-10.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Func = Callable[[np.ndarray], complex]


def scores(terms: Callable[[np.ndarray], np.ndarray], x) -> np.ndarray:
    """Derivatives of each element of ``terms(x)``: one row per element."""
    x = np.asarray(x, dtype=float)
    cols = []
    for i in range(x.size):
        z = x.astype(complex)
        z[i] += 1e-30j
        cols.append(np.imag(terms(z)) / 1e-30)
    return np.stack(cols, axis=-1)


def gradient(f: Func, x) -> np.ndarray:
    return scores(lambda z: np.atleast_1d(f(z)), x)[0]


def hessian(f: Func, x, step: float = 1e-3, scale=None, grad=None) -> np.ndarray:
    """Three-level Richardson extrapolation of differences of the gradient
    (``grad`` when the exact gradient is at hand, else the complex step)."""
    if grad is None:

        def grad(t):
            return gradient(f, t)

    x = np.asarray(x, dtype=float)
    size = np.maximum(np.abs(x), 1e-2) if scale is None else np.asarray(scale)
    H = np.empty((x.size, x.size))
    for i in range(x.size):
        table = []
        for level in range(3):
            h = step * size[i] / 2**level
            up, down = x.copy(), x.copy()
            up[i] += h
            down[i] -= h
            table.append((grad(up) - grad(down)) / (up[i] - down[i]))
        a = [(4 * table[j + 1] - table[j]) / 3 for j in range(2)]
        H[i] = (16 * a[1] - a[0]) / 15
    return (H + H.T) / 2


def maximise(f: Func, x, iterations: int = 30) -> np.ndarray:
    """Newton steps on exact derivatives from a point already near the maximum."""
    x = np.asarray(x, dtype=float)
    for _ in range(iterations):
        g = gradient(f, x)
        move = np.linalg.solve(hessian(f, x), g)
        x = x - move
        if np.max(np.abs(move) / np.maximum(np.abs(x), 1e-6)) < 1e-13:
            break
    return x


def newton_steps(terms, theta, scale, steps: int = 1) -> np.ndarray:
    """``theta`` after Newton steps on extrapolated central differences, for a
    likelihood ``terms(theta)`` that does not take complex numbers (compiled
    loops). From a reference's reported estimates this leads to the maximum of
    the common likelihood."""
    from statspai.timeseries import _smooth_derivs as sd

    theta = np.asarray(theta, dtype=float)
    scale = np.asarray(scale, dtype=float)

    def raw(t):
        return -float(np.sum(terms(t)))

    for _ in range(steps):
        g = sd.scores(raw, terms, theta, scale).sum(axis=0)
        theta = theta + np.linalg.solve(sd.information(raw, theta, scale), g)
    return theta
