"""Committed data of the composed-posterior seed study (parity round 2 of
2026-12-20, line seed3): one small data set per model, written once.

    python _generate_bayescomp_data.py

The protocol and the margins are in ``_generate_bayescomp_py.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import wrightomega
from scipy.stats import norm

HERE = Path(__file__).parent


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(HERE / f"bayescomp_{name}.csv", index=False, float_format="%.17g")


def endogenous(rng: np.random.Generator) -> pd.DataFrame:
    """Two instruments, one control, one effect modifier, correlated errors."""
    n = 160
    z1, z2, x, m = rng.normal(size=(4, n))
    v = rng.normal(size=n)
    d = 0.4 + 0.7 * z1 - 0.5 * z2 + 0.3 * x + v
    eps = 0.8 * v + 0.6 * rng.normal(size=n)
    m = 1.5 + m  # not centred: sp.bayes_hte_iv centres it
    tau = 1.0 + 0.5 * (m - 1.5)
    return pd.DataFrame(
        {
            "y": 0.5 + 1.0 * d - 0.4 * x + eps,
            "yh": 0.5 + tau * d - 0.4 * x + eps,
            "d": d,
            "z1": z1,
            "z2": z2,
            "x": x,
            "m": m,
        }
    )


def panel(rng: np.random.Generator) -> pd.DataFrame:
    """24 units, 8 periods, first treated in period 4 or 6, or never."""
    rows = []
    time = 0.4 * rng.normal(size=8)
    for i in range(24):
        g = [4, 6, -1][i % 3]
        a = rng.normal() + 0.5 * (g > 0)
        for t in range(8):
            post = int(t >= (4 if g == 4 else 6))
            x = rng.normal()
            eff = {4: 1.0, 6: 0.3, -1: 0.0}[g] * post
            y = 1.0 + a + time[t] + eff + 0.5 * x + 0.7 * rng.normal()
            rows.append((i, t, g, int(g > 0), post, x, y))
    return pd.DataFrame(
        rows, columns=["unit", "time", "cohort", "treat", "post", "x", "y"]
    )


def fuzzy(rng: np.random.Generator) -> pd.DataFrame:
    """Uptake jumps from 0.15 to 0.8 at zero; no mass exactly at the edges."""
    n = 400
    x = rng.uniform(-1.0, 1.0, size=n)
    u = rng.random(n)
    d = (u < np.where(x >= 0, 0.8, 0.15)).astype(int)
    y = 0.5 + 0.6 * x + 1.2 * d + 0.5 * (u - 0.5) + 0.6 * rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "x": x})


def selection(rng: np.random.Generator) -> pd.DataFrame:
    """Binary treatment with selection on levels and on gains; the
    instrument and the control are on scales far from one."""
    n = 400
    z, x, v = rng.normal(size=(3, n))
    d = (0.2 + 0.9 * z + 0.4 * x > v).astype(int)
    u = norm.cdf(v)
    y0 = 0.5 + 0.3 * x + 0.6 * (u - 0.5) + 0.4 * rng.normal(size=n)
    y = y0 + d * (1.5 - 1.8 * u)
    return pd.DataFrame({"y": y, "d": d, "z": 0.2 * z, "x": 5.0 * x})


def arma(rng: np.random.Generator) -> pd.DataFrame:
    """ARMA(1, 1) with mean 2 and, in ``walk``, an ARIMA(2, 1, 0)."""
    n = 60
    e = rng.normal(size=n + 100)
    w = np.zeros(n + 100)
    for t in range(1, n + 100):
        w[t] = 0.6 * w[t - 1] + e[t] + 0.4 * e[t - 1]
    a = rng.normal(size=n + 100)
    g = np.zeros(n + 100)
    for t in range(2, n + 100):
        g[t] = 0.5 * g[t - 1] - 0.3 * g[t - 2] + a[t]
    return pd.DataFrame({"level": 2.0 + w[100:], "walk": np.cumsum(0.2 + g[100:])})


def outcomes(rng: np.random.Generator) -> pd.DataFrame:
    """A count with too many zeros, a skewed continuous and a binary
    outcome, and five folds that are not balanced."""
    n = 120
    x = 2.0 + 1.5 * rng.normal(size=n)
    g = (rng.random(n) < 0.4).astype(int)
    mu = np.exp(0.2 + 0.25 * x - 0.5 * g)
    count = np.where(rng.random(n) < 0.12, 0, rng.poisson(mu))
    cont = 1.0 + 0.5 * x + 0.8 * g + 0.5 * (rng.gamma(6.0, 1.0, size=n) - 6.0)
    p = 1.0 / (1.0 + np.exp(-(-1.5 + 0.8 * x - 0.7 * g)))
    return pd.DataFrame(
        {
            "x": x,
            "g": g,
            "count": count,
            "cont": cont,
            "bin": (rng.random(n) < p).astype(int),
            "fold": rng.choice(5, size=n, p=[0.3, 0.25, 0.2, 0.15, 0.1]) + 1,
        }
    )


def brands(rng: np.random.Generator) -> pd.DataFrame:
    """500 purchases among three brands that differ in ``kappa``."""
    n = 500
    income = rng.normal(size=n)
    alpha, kappa = np.array([0.0, 0.6, 1.0]), np.array([-1.5, -0.5, 0.6])
    price = np.exp(0.35 * rng.normal(size=(n, 3)) + np.array([0.5, 0.2, 0.0]))
    c = alpha + 0.9 * income[:, None] - np.log(price)
    v = 2.5 * (c - np.real(wrightomega(c + kappa))) + rng.gumbel(size=(n, 3))
    return pd.DataFrame(
        {
            "trip": np.repeat(np.arange(n), 3),
            "brand": np.tile(["a", "b", "c"], n),
            "income": np.repeat(income, 3),
            "price": price.ravel(),
            "buy": (v == v.max(axis=1, keepdims=True)).astype(int).ravel(),
        }
    )


if __name__ == "__main__":
    makers = [endogenous, panel, fuzzy, selection, arma, outcomes, brands]
    for seed, make in enumerate(makers, start=20261221):
        write(make(np.random.default_rng(seed)), make.__name__)
