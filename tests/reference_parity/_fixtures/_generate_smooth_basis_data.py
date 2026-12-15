"""Synthetic data of the spline-basis, orthogonal-polynomial and smoother
fixtures (writes smooth_basis_data.csv)."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261214)
n = 120
x = np.round(rng.gamma(2.0, 4.0, n), 3)
x[:6] = x[6:12]  # ties
z = np.round(rng.uniform(-1.0, 1.0, n), 4)
w = rng.integers(1, 5, n)
y = np.round(3.0 * np.sin(x / 4.0) + 0.1 * x + rng.normal(0.0, 0.6, n), 5)
y[[20, 60, 100]] += np.array([6.0, -7.0, 8.0])  # outliers for robust fits
df = pd.DataFrame({"x": x, "z": z, "w": w, "y": y})
df.to_csv(Path(__file__).with_name("smooth_basis_data.csv"), index=False)
