"""Simulated series behind ``_generate_bayes_macro_R.R``.

Run from the repository root: ``python tests/reference_parity/_fixtures/
_generate_bayes_macro_data.py``. Writes ``bayes_macro_data.csv``: ``a, b`` a
bivariate VAR(1) with stochastic volatility, ``c1..c3`` one cointegrating
relation, ``x1..x6`` a one-factor model, ``g`` a GARCH(1, 1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

T = 160
rng = np.random.default_rng(20261215)
out = {}

y = np.zeros((T, 2))
h = np.cumsum(0.15 * rng.standard_normal((T, 2)), axis=0)
for t in range(1, T):
    e = np.exp(0.5 * h[t]) * rng.standard_normal(2)
    e[1] += 0.5 * e[0]
    y[t] = np.array([[0.5, 0.0], [0.3, 0.4]]) @ y[t - 1] + e
out["a"], out["b"] = y[:, 0], y[:, 1]

c = np.zeros((T, 3))
beta, alpha = np.array([1.0, -1.0, -0.5]), np.array([-0.3, 0.1, 0.1])
for t in range(1, T):
    c[t] = c[t - 1] + alpha * (beta @ c[t - 1]) + rng.standard_normal(3)
out.update({f"c{j + 1}": c[:, j] for j in range(3)})

f = np.zeros(T)
for t in range(1, T):
    f[t] = 0.7 * f[t - 1] + rng.standard_normal()
load = np.array([1.0, 0.8, -0.6, 0.5, 1.2, 0.2])
x = np.outer(f, load) + 0.7 * rng.standard_normal((T, 6))
out.update({f"x{j + 1}": x[:, j] for j in range(6)})

g, v = np.zeros(T), 1.0
for t in range(T):
    v = 0.2 + (0.25 * g[t - 1] ** 2 if t else 0.25) + 0.6 * v
    g[t] = np.sqrt(v) * rng.standard_normal()
out["g"] = g

pd.DataFrame(out).round(6).to_csv(
    Path(__file__).with_name("bayes_macro_data.csv"), index=False
)
