"""Data for the decomposition option parity (``scope_dec_data.csv``).

``y`` is a log wage, ``wage`` its level (the inequality indices need a
positive outcome), ``g`` the group with unequal sizes and unequal error
variances, so every reference vector and every covariance differs.
"""

import pathlib

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261223)
n = 503
g = (rng.uniform(size=n) < 0.38).astype(int)
educ = np.clip(np.round(rng.normal(12.5 - 0.8 * g, 2.4, n)), 6, 20)
exper = np.clip(rng.gamma(3.0, 5.0 - 0.7 * g, n), 0, 45).round(3)
urban = (rng.uniform(size=n) < 0.6 + 0.1 * g).astype(int)
sd = (0.30 + 0.12 * g) * (0.6 + 0.03 * educ)
y = (
    0.9
    + (0.085 - 0.02 * g) * educ
    + 0.012 * exper
    + 0.10 * urban
    - 0.12 * g
    + sd * rng.standard_normal(n)
).round(8)
d = pd.DataFrame(
    {
        "y": y,
        "wage": np.exp(y).round(8),
        "g": g,
        "educ": educ.astype(int),
        "exper": exper,
        "urban": urban,
    }
)
d.to_csv(pathlib.Path(__file__).with_name("scope_dec_data.csv"), index=False)
