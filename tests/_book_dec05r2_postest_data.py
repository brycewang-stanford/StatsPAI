"""Simulated data for the round-2 post-estimation items (2026-12-05).

Shared by ``tests/test_book_dec05r2_postest.py`` and
``tests/reference_parity/test_postest_dec05r2_parity.py``. Each frame was
written with ``float_format='%.17g'`` and read in Stata 18 with
``import delimited ..., asdouble`` (and in R with ``read.csv``) to produce
the reference numbers; fixed seeds, no downloads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["d1", "d2", "d3", "d4", "d5"]


def d1() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 400
    x1 = np.round(rng.normal(size=n), 3)
    x2 = np.round(rng.uniform(0, 2, size=n), 3)
    g = rng.integers(1, 4, size=n)
    cl = rng.integers(1, 21, size=n)
    eta = 0.3 + 0.5 * x1 - 0.4 * x2 + 0.3 * (g == 2) - 0.2 * (g == 3)
    ly = np.round(
        1.0 + 0.2 * x1 + 0.3 * x2 + 0.1 * g + rng.normal(scale=0.5, size=n), 4
    )
    yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    yc = rng.poisson(
        np.exp(0.2 + 0.3 * x1 + 0.2 * x2) * rng.gamma(2.0, 0.5, size=n)
    ).astype(float)
    return pd.DataFrame(
        dict(x1=x1, x2=x2, g=g.astype(float), cl=cl.astype(float), ly=ly, yb=yb, yc=yc)
    )


def d2() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 360
    lv = np.array([1, 2, 4, 7])
    e4 = lv[rng.integers(0, 4, size=n)]
    treat = rng.integers(1, 4, size=n)
    dep = rng.integers(1, 3, size=n)
    x = np.round(rng.normal(size=n), 3)
    y = np.round(
        5
        + 0.4 * e4
        - 0.03 * e4**2
        + 0.5 * x
        + 0.6 * (treat == 2)
        + 1.1 * (treat == 3)
        - 0.7 * (dep == 2)
        + 0.9 * (treat == 3) * (dep == 2)
        + rng.normal(size=n),
        4,
    )
    yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-0.5 + 0.2 * e4 + 0.4 * x)))).astype(
        float
    )
    return pd.DataFrame(
        dict(
            e4=e4.astype(float),
            treat=treat.astype(float),
            dep=dep.astype(float),
            x=x,
            y=y,
            yb=yb,
        )
    )


def d3() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    n = 120
    x1, x2, x3 = (np.round(rng.normal(size=n), 3) for _ in range(3))
    E = rng.multivariate_normal(
        [0, 0, 0], [[1, 0.5, 0.3], [0.5, 1, 0.4], [0.3, 0.4, 1]], size=n
    )
    y1 = np.round(1 + 0.5 * x1 - 0.3 * x2 + E[:, 0], 4)
    y2 = np.round(-1 + 0.45 * x1 + 0.2 * x3 + E[:, 1], 4)
    y3 = np.round(0.5 + 0.6 * x1 + 0.3 * x2 - 0.2 * x3 + E[:, 2], 4)
    return pd.DataFrame(dict(x1=x1, x2=x2, x3=x3, y1=y1, y2=y2, y3=y3))


def d4() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    for i in range(40):
        a = rng.normal(scale=0.5)
        T = int(rng.integers(3, 7))
        for t in range(T):
            x = round(float(rng.normal()), 3)
            rows.append(
                (i + 1, t + 1, x, round(1 + 0.5 * x + a + float(rng.normal()), 4))
            )
    return pd.DataFrame(rows, columns=["id", "t", "x", "y"])


def d5() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 300
    x, z1, z2, z3 = (np.round(rng.normal(size=n), 3) for _ in range(4))
    cl = rng.integers(1, 26, size=n)
    u = rng.normal(size=n)
    d1 = np.round(0.8 * z1 + 0.4 * z2 + 0.3 * x + 0.6 * u + rng.normal(size=n), 4)
    d2 = np.round(0.7 * z3 - 0.2 * x - 0.4 * u + rng.normal(size=n), 4)
    y = np.round(1 + 0.5 * d1 - 0.3 * d2 + 0.4 * x + u, 4)
    return pd.DataFrame(
        dict(x=x, z1=z1, z2=z2, z3=z3, cl=cl.astype(float), d1=d1, d2=d2, y=y)
    )
