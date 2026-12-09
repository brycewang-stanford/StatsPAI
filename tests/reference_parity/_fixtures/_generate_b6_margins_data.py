"""Data for tests/test_b6_margins_stata.py (b6_margins_data.csv).

A stratified, clustered sample with sampling weights and four outcomes:
binary ``yb``, count ``yc``, positive ``ypos`` and ``ycens`` (left-censored
at 0). Values are rounded so the CSV round trip is exact. Run from this
directory: ``python _generate_b6_margins_data.py``.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261209)
n = 600
st = np.repeat(np.arange(1, 7), 100)
psu = np.tile(np.repeat([1, 2, 3, 4], 25), 6)
x = np.round(rng.normal(40, 10, n), 2)
g = rng.integers(1, 4, n)
h = rng.integers(0, 2, n)
pw = np.round(rng.uniform(1, 5, n), 3)
eta = -3 + 0.06 * x + 0.4 * (g == 2) - 0.5 * (g == 3) + 0.7 * h - 0.02 * x * h
yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
yc = rng.poisson(np.exp(-1 + 0.03 * x + 0.3 * h + 0.2 * (g == 3)))
ypos = np.round(
    np.exp(1 + 0.02 * x + 0.3 * h - 0.2 * (g == 2) + rng.normal(0, 0.3, n)), 4
)
lat = -2 + 0.05 * x + 0.8 * h - 0.4 * (g == 2) + rng.normal(0, 1.5, n)
ycens = np.round(np.maximum(lat, 0.0), 4)
pd.DataFrame(
    dict(yb=yb, yc=yc, ypos=ypos, ycens=ycens, x=x, g=g, h=h, st=st, psu=psu, pw=pw)
).to_csv("b6_margins_data.csv", index=False)
