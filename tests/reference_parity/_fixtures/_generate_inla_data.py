"""Synthetic data of the R-INLA comparison: ``python _generate_inla_data.py``.

Writes ``inla_data.csv`` (one block of rows per model, column ``model``).
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(20261214)

# A: counts in 15 exchangeable groups, with exposure
n = 90
g = np.arange(n) % 15
x = rng.normal(size=n).round(4)
e = rng.uniform(0.5, 3.0, n).round(3)
u = 0.5 * rng.normal(size=15)
a = pd.DataFrame({"model": "A", "x": x, "g": g + 1, "e": e})
a["y"] = rng.poisson(e * np.exp(0.2 + 0.4 * x + u[g]))
# B: grouped binomial over time, second-order random walk
t = np.repeat(np.arange(1, 31), 2)
x = rng.normal(size=60).round(4)
m = rng.integers(2, 9, 60)
eta = -0.3 + 0.5 * x + 1.2 * np.sin(t / 5)
b = pd.DataFrame({"model": "B", "x": x, "g": t, "e": m})
b["y"] = rng.binomial(m, 1 / (1 + np.exp(-eta)))
# C: gaussian with an AR(1) effect observed twice per period
t = np.repeat(np.arange(1, 41), 2)
r = np.empty(40)
r[0] = rng.normal() * 0.8
for s in range(1, 40):
    r[s] = 0.7 * r[s - 1] + 0.8 * np.sqrt(1 - 0.49) * rng.normal()
x = rng.normal(size=80).round(4)
c = pd.DataFrame({"model": "C", "x": x, "g": t, "e": 1.0})
c["y"] = (1.0 - 0.5 * x + r[t - 1] + 0.5 * rng.normal(size=80)).round(5)
# D: counts on a 6 x 6 lattice, structured and unstructured effects
idx = np.arange(36)
rr, cc = idx // 6, idx % 6
field = 0.5 * np.sin(rr / 1.5) + 0.4 * np.cos(cc / 2.0)
x = rng.normal(size=36).round(4)
e = rng.uniform(2, 12, 36).round(3)
d = pd.DataFrame({"model": "D", "x": x, "g": idx + 1, "e": e})
d["y"] = rng.poisson(e * np.exp(0.1 + 0.3 * x + field + 0.2 * rng.normal(size=36)))
# E: overdispersed counts, scaled first-order random walk
t = np.repeat(np.arange(1, 21), 4)
x = rng.normal(size=80).round(4)
mu = np.exp(1.0 + 0.3 * x + 0.5 * np.cos(t / 3))
f = pd.DataFrame({"model": "E", "x": x, "g": t, "e": 1.0})
f["y"] = rng.negative_binomial(4, 4 / (4 + mu))
pd.concat([a, b, c, d, f]).to_csv(HERE / "inla_data.csv", index=False)
