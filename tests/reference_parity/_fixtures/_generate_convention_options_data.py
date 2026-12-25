"""Data of test_convention_options_parity.py (run once; the CSV is committed)."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261225)
n = 240
x1 = np.round(rng.uniform(0, 12, n), 2)
x2 = np.round(rng.normal(3, 2, n), 2)
d = (rng.uniform(size=n) < 0.4).astype(int)
x1sq = np.round(x1**2, 4)
y = np.round(1 + 0.4 * x1 - 0.03 * x1sq + 0.2 * x2 + 0.5 * d + rng.normal(size=n), 4)
w = rng.integers(1, 6, n)
walk = np.round(np.cumsum(rng.normal(size=n)), 4)
count = rng.poisson(np.exp(0.4 + 0.08 * x1 - 0.05 * x2))
lon, lat = np.round(rng.uniform(size=n), 6), np.round(rng.uniform(size=n), 6)
frame = pd.DataFrame(
    dict(t=np.arange(1, n + 1), y=y, x1=x1, x1sq=x1sq, x2=x2, d=d, w=w)
).assign(walk=walk, count=count, lon=lon, lat=lat)
frame.to_csv(Path(__file__).with_name("convention_options_data.csv"), index=False)
