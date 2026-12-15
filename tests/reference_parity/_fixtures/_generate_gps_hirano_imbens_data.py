"""Synthetic data for the Hirano-Imbens dose-response checks (seeded)."""

import numpy as np
import pandas as pd

rng = np.random.default_rng(404)
n = 250
x1 = rng.normal(size=n).round(4)
x2 = rng.uniform(0, 2, n).round(4)
x3 = (rng.uniform(size=n) < 0.5).astype(int)
t = np.exp(0.3 + 0.4 * x1 + 0.3 * x2 - 0.2 * x3 + rng.normal(size=n) * 0.6).round(4)
y = (1 + 0.8 * np.log1p(t) + 0.5 * x1 - 0.2 * t * 0.1 + rng.normal(size=n)).round(4)
yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-0.8 + 0.4 * t + 0.4 * x1)))).astype(int)
pd.DataFrame(dict(y=y, yb=yb, t=t, x1=x1, x2=x2, x3=x3)).to_csv(
    "gps_hirano_imbens_data.csv", index=False
)
