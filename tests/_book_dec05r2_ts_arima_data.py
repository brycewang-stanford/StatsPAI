"""Simulated series for the time-series tests of the December 2026 book
reports (round 2). Each generator reproduces, byte for byte, the CSV that
was given to R and Stata for the reference numbers in the tests (values
rounded to 4 decimals, so the files and these frames are identical)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.signal import lfilter


def dw_frames() -> Dict[int, pd.DataFrame]:
    """Regressions with AR(1) errors, n = 40 and n = 150 (dw40 / dw150)."""
    rng = np.random.default_rng(20261205)
    out = {}
    for n in (40, 150):
        x1 = rng.normal(size=n)
        x2 = rng.uniform(size=n)
        e = np.zeros(n)
        u = rng.normal(size=n)
        for t in range(1, n):
            e[t] = 0.4 * e[t - 1] + u[t]
        y = 1 + 0.5 * x1 - x2 + e
        out[n] = pd.DataFrame({"y": y, "x1": x1, "x2": x2}).round(4)
    return out


def ar2_and_arma11() -> Dict[str, pd.DataFrame]:
    """An AR(2) around 5 (ar2.csv) and an ARMA(1, 1) around 2 with its
    cumulated level and a time index (arma11b.csv)."""
    rng = np.random.default_rng(51205)
    n = 200
    e = rng.normal(size=n + 50)
    x = np.zeros(n + 50)
    for t in range(2, n + 50):
        x[t] = 0.6 * x[t - 1] - 0.3 * x[t - 2] + e[t]
    ar2 = pd.DataFrame({"x": np.round(5 + x[50:], 4)})
    n = 150
    e = rng.normal(size=n + 50)
    x = np.zeros(n + 50)
    for t in range(1, n + 50):
        x[t] = 0.5 * x[t - 1] + e[t] + 0.4 * e[t - 1]
    arma = pd.DataFrame({"x": np.round(2 + x[50:], 4)})
    arma["lvl"] = np.round(np.cumsum(arma["x"]), 4)
    arma["t"] = np.arange(1, n + 1)
    return {"ar2": ar2, "arma11": arma}


def xy_frame() -> pd.DataFrame:
    """Two related series, y a lagged noisy copy of an AR(1) x (xy.csv)."""
    rng = np.random.default_rng(71205)
    n = 230
    e = rng.normal(size=n + 20)
    x = np.zeros(n + 20)
    for t in range(1, n + 20):
        x[t] = 0.6 * x[t - 1] + e[t]
    y = np.zeros(n + 20)
    y[3:] = 0.8 * x[:-3] + 0.5 * rng.normal(size=n + 17)
    return pd.DataFrame({"x": np.round(x[20:], 4), "y": np.round(y[20:], 4)})


def fd_frame() -> pd.DataFrame:
    """ARFIMA(1, 0.3, 0) around 10 (y) and ARFIMA(0, 0.25, 1) (z), n = 500
    (fd.csv)."""
    rng = np.random.default_rng(91205)
    n, burn = 500, 3000

    def fn(d: float, e: np.ndarray) -> np.ndarray:
        j = np.arange(1, e.size)
        psi = np.r_[1.0, np.cumprod((j - 1 + d) / j)]
        return np.convolve(e, psi)[: e.size]

    e = rng.normal(size=n + burn)
    y = lfilter([1.0], [1.0, -0.4], fn(0.3, e))[burn:]
    e2 = rng.normal(size=n + burn)
    z = fn(0.25, lfilter([1.0, 0.3], [1.0], e2))[burn:]
    return pd.DataFrame(
        {"t": np.arange(1, n + 1), "y": np.round(10 + y, 4), "z": np.round(z, 4)}
    )


def ucm_frame() -> pd.DataFrame:
    """Local linear trend plus a stochastic quarterly seasonal (y), and the
    same plus 0.8 x (y2), n = 160 (ucm2.csv)."""
    rng = np.random.default_rng(41205)
    n = 160
    lvl = np.zeros(n)
    slope = np.zeros(n)
    g = np.zeros(n + 3)
    g[:3] = [1.5, -0.5, -2.0]
    for t in range(1, n):
        slope[t] = slope[t - 1] + 0.05 * rng.normal()
        lvl[t] = lvl[t - 1] + slope[t - 1] + 0.4 * rng.normal()
    for t in range(3, n + 3):
        g[t] = -(g[t - 1] + g[t - 2] + g[t - 3]) + 0.3 * rng.normal()
    y = 10 + lvl + g[3:] + 0.5 * rng.normal(size=n)
    x = rng.normal(size=n)
    y2 = y + 0.8 * x
    return pd.DataFrame(
        {
            "t": np.arange(1, n + 1),
            "y": np.round(y, 4),
            "y2": np.round(y2, 4),
            "x": np.round(x, 4),
        }
    )
