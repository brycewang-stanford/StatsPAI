"""Synthetic returns for the multivariate GARCH reference fixtures.

Writes ``mgarch_data.csv``: 800 rows of three series from a DCC-GARCH(1,1)
process with Student t(8) innovations, and a regressor ``x`` (a persistent
standard normal AR(1)) that enters the mean of ``r1``. Run from this folder:
``python _generate_mgarch_data.py``. Nothing here is fitted.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261214)
T, burn = 800, 300
omega = np.array([0.06, 0.10, 0.08])
alpha = np.array([0.08, 0.12, 0.07])
beta = np.array([0.87, 0.78, 0.88])
a, b = 0.06, 0.88
R = np.array([[1.0, 0.55, 0.30], [0.55, 1.0, 0.40], [0.30, 0.40, 1.0]])
mu = np.array([0.05, 0.10, 0.02])
nu = 8.0
h = omega / (1 - alpha - beta)
Q = R.copy()
z = np.zeros(3)
eps = np.zeros(3)
x = 0.0
rows = []
for t in range(T + burn):
    h = omega + alpha * eps**2 + beta * h if t else h
    Q = (1 - a - b) * R + a * np.outer(z, z) + b * Q if t else Q
    d = np.sqrt(np.diag(Q))
    Rt = Q / np.outer(d, d)
    g = rng.standard_normal(3) * np.sqrt((nu - 2) / rng.chisquare(nu))
    z = np.linalg.cholesky(Rt) @ g
    eps = np.sqrt(h) * z
    x = 0.5 * x + np.sqrt(0.75) * rng.standard_normal()
    if t >= burn:
        r = mu + eps
        r[0] += 0.2 * x
        rows.append([t - burn + 1, *np.round(r, 6), round(x, 6)])
out = pd.DataFrame(rows, columns=["t", "r1", "r2", "r3", "x"])
out.to_csv(Path(__file__).with_name("mgarch_data.csv"), index=False)
