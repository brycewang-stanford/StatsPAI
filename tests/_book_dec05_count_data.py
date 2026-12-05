"""Simulated data shared by ``test_book_dec05_count.py`` and its reference
parity file. Values are rounded so that a CSV round trip is exact; the
Stata / R reference numbers in the tests were computed on these frames
written with ``DataFrame.to_csv`` (Stata ``import delimited, asdouble``).
"""

import numpy as np
import pandas as pd


def counts() -> pd.DataFrame:
    """Overdispersed counts for poisson / nbreg / dispersiontest."""
    rng = np.random.default_rng(20261205)
    n = 300
    x1 = np.round(rng.normal(size=n), 3)
    x2 = rng.integers(0, 2, n).astype(float)
    mu = np.exp(0.4 + 0.5 * x1 - 0.3 * x2)
    y = rng.negative_binomial(1.5, 1.5 / (1.5 + mu)).astype(float)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def zero_counts() -> pd.DataFrame:
    """Counts with excess zeros for zip / zinb / hurdle."""
    rng = np.random.default_rng(7)
    n = 500
    x1 = np.round(rng.normal(size=n), 3)
    x2 = rng.integers(0, 2, n).astype(float)
    z1 = np.round(rng.normal(size=n), 3)
    mu = np.exp(0.6 + 0.4 * x1 - 0.3 * x2)
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float)
    structural = rng.random(n) < 1.0 / (1.0 + np.exp(-(-0.8 + 0.9 * z1)))
    y[structural] = 0.0
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "z1": z1})


def gee_panel() -> pd.DataFrame:
    """Balanced panel, 60 clusters of 4, for sp.gee."""
    rng = np.random.default_rng(11)
    g, t = np.repeat(np.arange(60), 4), np.tile(np.arange(4), 60)
    u = rng.normal(size=60)[g]
    x = np.round(rng.normal(size=240), 3)
    y = np.round(1.0 + 0.5 * x + u + rng.normal(size=240), 3)
    return pd.DataFrame({"id": g, "t": t, "x": x, "y": y})


def nb_panel() -> pd.DataFrame:
    """Count panel with a three-level factor, for sp.xtnbreg."""
    rng = np.random.default_rng(5)
    rows = []
    for u in range(40):
        a = rng.normal(0, 0.4)
        for t in range(6):
            g = int(rng.integers(0, 3))
            x = round(float(rng.normal()), 3)
            mu = np.exp(0.3 + 0.4 * x + 0.3 * (g == 1) - 0.2 * (g == 2) + a)
            y = int(rng.poisson(rng.gamma(2, mu / 2)))
            rows.append(dict(id=u, t=t, g=g, x=x, y=y))
    return pd.DataFrame(rows)


def grouped_binomial() -> pd.DataFrame:
    """Grouped binomial counts with frequency weights, for sp.glm."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {"x": rng.normal(size=30).round(3), "T": 20, "w": rng.integers(1, 5, 30)}
    )
    d["s"] = rng.binomial(20, 0.4, 30)
    d["f"] = d["T"] - d["s"]
    return d


def fractional() -> pd.DataFrame:
    """Fractional outcome with a quadratic and a factor, for sp.fracreg."""
    rng = np.random.default_rng(3)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n).round(3), "g": rng.integers(0, 3, n)})
    eta = 0.2 + 0.5 * d["x"] - 0.3 * d["x"] ** 2 + 0.4 * (d["g"] == 1)
    d["y"] = np.clip(1 / (1 + np.exp(-eta)) + rng.normal(0, 0.1, n), 0, 1).round(4)
    return d
