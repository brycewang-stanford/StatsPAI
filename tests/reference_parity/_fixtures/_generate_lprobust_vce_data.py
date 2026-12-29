"""Data for the vce= and cluster= parity of sp.lprobust (30 clusters)."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261229)
n, groups = 420, 30
g = rng.integers(0, groups, n)
x = rng.uniform(-1, 2, n)
y = np.sin(1.7 * x) + 0.3 * x**2 + 0.35 * rng.normal(size=groups)[g]
y = y + (0.25 + 0.15 * np.abs(x)) * rng.normal(size=n)
frame = pd.DataFrame({"y": y, "x": x, "g": g + 1})
frame.to_csv(
    Path(__file__).with_name("lprobust_vce_data.csv"), index=False, float_format="%.17g"
)
