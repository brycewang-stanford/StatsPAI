"""Data for the time-series option parity (``scope_ts_data.csv``), 200 quarters.

``a`` is an ARMA(1,1) around 1.5 with a seasonal AR term and the regressor
``w``; ``j`` its integrated counterpart with drift; ``i`` is a seasonal random walk with drift; ``y1``-``y3`` a VAR(2);
``g`` an observed shock.
"""

import pathlib

import numpy as np
import pandas as pd

rng = np.random.default_rng(31)
n, burn = 200, 100
e = rng.normal(size=n + burn)
u = np.zeros(n + burn)
v = np.zeros(n + burn)
for t in range(5, n + burn):
    u[t] = 0.6 * u[t - 1] + 0.4 * u[t - 4] - 0.24 * u[t - 5] + e[t] + 0.35 * e[t - 1]
    v[t] = 0.05 + e[t] - 0.4 * e[t - 1] - 0.5 * e[t - 4] + 0.2 * e[t - 5]
w = np.zeros(n + burn)
for t in range(1, n + burn):
    w[t] = 0.5 * w[t - 1] + rng.normal()
i = np.zeros(n + burn)
for t in range(5, n + burn):
    i[t] = i[t - 1] + i[t - 4] - i[t - 5] + 0.6 * v[t]
A1 = np.array([[0.5, 0.1, 0.0], [0.2, 0.4, 0.1], [0.0, 0.2, 0.3]])
A2 = np.array([[-0.2, 0.0, 0.1], [0.0, 0.1, 0.0], [0.1, 0.0, 0.2]])
L = np.array([[1, 0, 0], [0.4, 0.9, 0], [-0.2, 0.3, 0.8]])
y = np.zeros((n + burn, 3))
g = rng.normal(size=n + burn)
for t in range(2, n + burn):
    y[t] = A1 @ y[t - 1] + A2 @ y[t - 2] + L @ rng.normal(size=3)
    y[t, 0] += 0.5 * g[t] + 0.3 * w[t]
d = pd.DataFrame(y[burn:], columns=["y1", "y2", "y3"])
d.insert(0, "t", np.arange(1, n + 1))
d["a"], d["i"] = (1.5 + u + 0.4 * w)[burn:], i[burn:] - i[burn]
z = np.cumsum((0.1 + u - 0.4 * np.roll(u, 4))[burn:])  # one unit root
d["j"] = z - z[0]
d["w"], d["g"] = w[burn:], g[burn:]
d.round(6).to_csv(pathlib.Path(__file__).with_name("scope_ts_data.csv"), index=False)
