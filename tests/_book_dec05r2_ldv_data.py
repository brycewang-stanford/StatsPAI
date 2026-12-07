"""Simulated data for the 2026-12-05 round-2 LDV tests (book problems).

The same generators wrote the CSV files read by Stata 18 for the reference
numbers; values are rounded to 4 decimals (3 for the choice data) so both
sides see identical inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["make", "make_choice"]


def make(n: int = 400, seed: int = 20261205) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = np.round(rng.normal(size=n), 4)
    x2 = np.round(rng.uniform(0, 2, size=n), 4)
    z = np.round(rng.uniform(0, 1, size=n), 4)
    g = rng.integers(0, 40, size=n)
    sig = np.exp(0.3 + 0.8 * z)
    y = np.round(1.0 + 0.5 * x1 - 0.7 * x2 + sig * rng.normal(size=n), 4)
    yb = (0.2 + 0.8 * x1 - 0.5 * x2 + np.exp(0.6 * z) * rng.normal(size=n) > 0).astype(
        int
    )
    mu = np.exp(0.3 + 0.4 * x1 - 0.2 * x2)
    cnt = rng.poisson(mu * rng.gamma(2.0, 0.5, size=n))
    t = np.round(rng.weibull(1.5, size=n) * np.exp(0.5 + 0.3 * x1), 4) + 0.01
    out = pd.DataFrame(
        dict(id=np.arange(1, n + 1), x1=x1, x2=x2, z=z, g=g, y=y, yb=yb, cnt=cnt, t=t)
    )
    out["ycat"] = 1 + (out["y"] > 0).astype(int) + (out["y"] > 1.5).astype(int)
    return out


def make_choice(n_case: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    alts = ["bus", "car", "train"]
    rows = []
    for c in range(1, n_case + 1):
        income = round(float(rng.uniform(1, 5)), 3)
        cost = np.round(rng.uniform(1, 10, 3), 3)
        asc = np.array([0.0, 0.5, 0.2])
        gam = np.array([0.0, 0.4, 0.1])
        u = asc + gam * income - 0.3 * cost + rng.gumbel(size=3)
        ch = int(np.argmax(u))
        for j, a in enumerate(alts):
            rows.append(
                dict(case=c, mode=a, choice=int(j == ch), cost=cost[j], income=income)
            )
    return pd.DataFrame(rows)
