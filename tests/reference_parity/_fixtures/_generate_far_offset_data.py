"""Data of ``test_far_offset_Stata_parity.py``: a calendar year, the log of a
population around 65 million, and outcomes for the models that take them.

Run from this folder, then ``far_offset_Stata.do`` in Stata.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(1229)
ids, t = 150, 5
n = ids * t
g = np.repeat(np.arange(ids), t)
year = rng.integers(1995, 2025, n)
w = rng.normal(size=n)
lpop = np.round(rng.normal(18.0, 0.6, n), 8)
u = np.repeat(rng.normal(scale=0.4, size=ids), t)
trend = 0.02 * (year - 2010)
mu = np.exp(0.8 + 0.3 * w + (lpop - 18.0) + u)
eta = 0.3 * w + trend + u
frame = pd.DataFrame(
    {
        "id": g,
        "t": np.tile(np.arange(t), ids),
        "year": year,
        "w": np.round(w, 8),
        "lpop": lpop,
        "o40": np.round(0.02 * year, 8),
        "c": rng.poisson(np.exp(0.5 + eta)),
        "nb": rng.negative_binomial(2, 2 / (2 + mu)),
        "b": (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int),
        "m": rng.integers(0, 3, n),
        "l": np.round(eta + rng.normal(size=n), 8),
    }
)
frame["o3"] = np.digitize(eta + rng.logistic(size=n), [-0.7, 0.8])
frame.to_csv("far_offset_data.csv", index=False)
