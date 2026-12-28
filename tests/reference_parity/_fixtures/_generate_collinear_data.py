"""Data for the collinear-regressor references (``collinear_*.csv``).

Run from the repository root::

    python tests/reference_parity/_fixtures/_generate_collinear_data.py

``collinear_panel.csv``: 20 units, 12 periods, rows with ``unb == 0`` leave
gaps when dropped. ``x1``, ``x2`` are ordinary regressors; ``dd = 2 x1``,
``s = x1 + x2``, ``big = 100 x1 - x2``, ``g1 + g2 + g3 = 1``, ``c = 3``; ``z``
is constant within units, ``w = 2 x1 + z``, ``w5 = 0.5 x1 + z``; ``p = 2 x1``
in units 1-3 only and ``q`` is constant in units 1-2 only; ``first`` marks
period 1; ``dm + df = 1`` with ``dm`` constant within units; ``yr, yr2,
yr3`` are the powers of a calendar year, close to collinear only, and ``u1, u2,
u3`` those of the year less 1996, which span the same space. ``collinear_spatial.csv`` and ``collinear_W.csv``: a 9 x 9 grid.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def powers(d: pd.DataFrame, year: pd.Series) -> pd.DataFrame:
    for p, a, b in ((1, "yr", "u1"), (2, "yr2", "u2"), (3, "yr3", "u3")):
        d[a], d[b] = year**p, (year - 1996) ** p
    return d


def panel() -> pd.DataFrame:
    rng = np.random.default_rng(20261228)
    rows = []
    f = rng.normal(size=12)
    for i in range(20):
        e, a, z = 0.0, rng.normal(), round(rng.normal(), 2)
        for t in range(1, 13):
            e = 0.4 * e + rng.normal()
            rows.append((i + 1, t, a, z, e, f[t - 1]))
    d = pd.DataFrame(rows, columns=["id", "t", "a", "z", "e", "f"])
    n = len(d)
    d["x1"] = (rng.normal(size=n) + 0.4 * d.a).round(3)
    d["x2"] = (rng.normal(size=n) * 1.5 + 0.3 * d.f).round(3)
    d["y"] = (1 + 0.5 * d.x1 - 0.3 * d.x2 + 0.4 * d.z + d.a + 0.5 * d.f + d.e).round(4)
    d["cnt"] = rng.poisson(np.exp(0.2 + 0.3 * d.x1 - 0.2 * d.x2 + 0.5 * d.a))
    d["s"] = (d.x1 + d.x2).round(3)
    d["dd"] = (2 * d.x1).round(3)
    d["big"] = (100 * d.x1 - d.x2).round(3)
    g = rng.integers(1, 4, size=n)
    for j in (1, 2, 3):
        d[f"g{j}"] = (g == j).astype(int)
    d["c"] = 3
    d["p"] = rng.normal(size=n).round(3)
    d.loc[d.id <= 3, "p"] = (2 * d.x1[d.id <= 3]).round(3)
    d["q"] = rng.normal(size=n).round(3)
    d.loc[d.id <= 2, "q"] = 4.0
    d["w"] = (2 * d.x1 + d.z).round(3)
    d["w5"] = (0.5 * d.x1 + d.z).round(4)
    d["first"] = (d.t == 1).astype(int)
    d["expo"] = rng.uniform(1, 3, size=n).round(2)
    # zero to two rows of a unit go, so that every CCE regression stays feasible
    gone = [
        i * 12 + t
        for i in range(20)
        for t in rng.choice(12, size=int(rng.integers(0, 3)), replace=False)
    ]
    d["unb"] = 1
    d.loc[gone, "unb"] = 0
    d["dm"] = (d.id <= 9).astype(int)
    d["df"] = 1 - d.dm
    d = powers(d, 1990 + d.t)
    return d.drop(columns=["a", "e", "f"])


def spatial() -> tuple:
    rng = np.random.default_rng(7)
    s = 9
    n = s * s
    B = np.zeros((n, n), dtype=int)
    for i in range(s):
        for j in range(s):
            for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                if 0 <= i + a < s and 0 <= j + b < s:
                    B[i * s + j, (i + a) * s + j + b] = 1
    W = B / B.sum(axis=1, keepdims=True)
    x1 = rng.normal(size=n).round(3)
    x2 = (rng.normal(size=n) * 1.4).round(3)
    z1, z2 = rng.normal(size=n).round(3), rng.normal(size=n).round(3)
    u = rng.normal(size=n)
    d = (0.5 * x1 + 0.8 * z1 + 0.4 * z2 + 0.5 * u + rng.normal(size=n)).round(4)
    y = np.linalg.solve(np.eye(n) - 0.3 * W, 1 + 1.2 * d + 0.3 * x1 - 0.4 * x2 + u)
    out = pd.DataFrame(
        dict(sid=np.arange(1, n + 1), y=y.round(5), d=d, x1=x1, x2=x2, z1=z1, z2=z2)
    )
    out["dd"] = (2 * x1).round(3)
    out["s"] = (x1 + x2).round(3)
    out["c"] = 3
    out["zz"] = (2 * z1).round(3)
    out["d2"] = (2 * d).round(4)
    out["dx"] = (d + x1).round(4)
    g = rng.integers(1, 4, size=n)
    for j in (1, 2, 3):
        out[f"g{j}"] = (g == j).astype(int)
    return powers(out, 1990 + 7 * out["sid"] % 13), B


if __name__ == "__main__":
    panel().to_csv(HERE / "collinear_panel.csv", index=False)
    frame, B = spatial()
    frame.to_csv(HERE / "collinear_spatial.csv", index=False)
    pd.DataFrame(B).to_csv(HERE / "collinear_W.csv", index=False, header=False)
