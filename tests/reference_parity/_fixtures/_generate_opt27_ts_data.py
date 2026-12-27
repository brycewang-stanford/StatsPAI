"""Data for the option comparisons of the time-series functions (2026-12-27).

``opt27_ts_data.csv``: 240 periods. ``z`` is rounded to one decimal, so that a
threshold on it has ties; ``w`` is ``y1`` with the first five values missing;
``q`` is quarterly with a level far from zero; ``r1`` ... ``r3`` are daily
returns; ``m`` is ``y1`` in units of 1e4. Run: python <this file>
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(271227)
T = 240
e = rng.normal(size=(T, 6))
z = np.zeros(T)
y1, y2, y3, st = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
for t in range(1, T):
    z[t] = 0.6 * z[t - 1] + 0.8 * e[t, 0]
    low = z[t - 1] <= 0.2
    y1[t] = (
        (0.4 + 0.5 * y1[t - 1]) if low else (-0.3 - 0.3 * y1[t - 1] + 0.3 * y2[t - 1])
    )
    y1[t] += 0.7 * e[t, 1]
    y2[t] = 0.1 + 0.2 * y1[t - 1] + 0.5 * y2[t - 1] + 0.3 * e[t, 1] + 0.9 * e[t, 2]
    y3[t] = 0.7 * y3[t - 1] - 0.2 * y2[t - 1] + 1.1 * e[t, 3]
    G = 1 / (1 + np.exp(-3 * (z[t - 1] - 0.1)))
    st[t] = (0.8 * st[t - 1] + 0.3) * (1 - G) + (-0.5 * st[t - 1] - 0.4) * G
    st[t] += 0.6 * e[t, 4]
trend = np.arange(T)
season = np.array([3.0, -1.0, -4.0, 2.0])[trend % 4]
q = 500 + 0.8 * trend + season * 5 + np.cumsum(rng.normal(size=T)) * 2
h = np.ones(3) * 1e-4
r = np.zeros((T, 3))
L = np.linalg.cholesky([[1, 0.5, 0.2], [0.5, 1, 0.3], [0.2, 0.3, 1]])
for t in range(T):
    shock = L @ rng.standard_t(6, size=3) * np.sqrt(4 / 6)
    if t:
        h = 5e-6 + 0.1 * r[t - 1] ** 2 + 0.85 * h
    r[t] = np.sqrt(h) * shock
d = pd.DataFrame(
    dict(y1=y1, y2=y2, y3=y3, z=np.round(z, 1), st=st, q=q, x1=e[:, 5], x2=e[:, 0])
).round(8)
d["w"] = d["y1"].where(d.index >= 5)
d["m"] = d["y1"] * 1e4
d[["r1", "r2", "r3"]] = r.round(8)
d.insert(0, "t", trend + 1)
d.to_csv(Path(__file__).with_name("opt27_ts_data.csv"), index=False)
