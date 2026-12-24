"""Data for test_parts_m1_misc_parity.py (simulated).

python tests/reference_parity/_fixtures/_generate_parts_m1_misc_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

g = np.random.default_rng(20261224)
G, T = 20, 15
n = G * T
i = np.repeat(np.arange(1, G + 1), T)
t = np.tile(np.arange(1, T + 1), G)
a = g.normal(size=G)[i - 1]
x1 = g.normal(size=n) + 0.4 * a
x2 = g.normal(size=n)
slope = 1 + 0.4 * g.normal(size=G)[i - 1]
e = g.normal(size=n) * np.exp(0.3 * x2)
y = 0.5 + slope * x1 - 0.5 * x2 + 0.6 * a + e
d = pd.DataFrame({"id": i, "t": t, "arm": (i - 1) % 3 + 1, "x1": x1, "x2": x2, "y": y})
d["ybin"] = (0.3 + 0.8 * x1 - 0.4 * x2 + np.exp(0.3 * x2) * g.normal(size=n) > 0) * 1
d["xneg"] = g.normal(size=n) * 1.5 + 0.5  # not positive everywhere
d["yfp"] = np.log(d.xneg - d.xneg.min() + 1) + 0.3 * x2 + 0.3 * g.normal(size=n)
# four rows that rreg's Cook's distance screen removes (D > 1)
d["yout"] = y
d["xout"] = x1
rows = [10, 77, 150, 240]
d.loc[rows, "xout"] = [30.0, -28.0, 35.0, 26.0]
d.loc[rows, "yout"] = [-60.0, 70.0, 80.0, -75.0]
latent = g.normal(size=n)
cut = [-0.8, 0.1, 0.9]
d["rater_a"] = 1 + np.searchsorted(cut, latent + 0.5 * g.normal(size=n))
d["rater_b"] = 1 + np.searchsorted(cut, latent + 0.5 * g.normal(size=n))
# threshold regression within units: slope of x1 changes at q = 0.4
q = g.normal(size=n)
d["q"] = q
d["yth"] = 2 * a + np.where(q <= 0.4, 1.0, 2.0) * x1 + 0.5 * g.normal(size=n)
# negative within-group correlation: Honda's statistic is negative
d["yneg"] = 1 + 0.5 * x1 + (e - pd.Series(e).groupby(i).transform("mean")).to_numpy()
d["keep"] = (g.uniform(size=n) > 0.15).astype(int)  # an unbalanced panel
d.round(6).to_csv(Path(__file__).parent / "parts_m1_misc.csv", index=False)
