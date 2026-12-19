"""Synthetic data of the lowess / histogram / lprobust-grid fixtures
(writes nonpar1_smooth.csv). Run once; R, Stata and the tests read the
same bytes.

Columns: ``x`` (rounded to one decimal, so it has ties), ``x2`` (four
decimals, no ties), ``y`` (smooth signal plus noise, three outliers),
``b`` (binary, for Stata ``lowess, logit``), ``g`` (right-skewed, for the
histogram rules), ``c`` (evaluation points of the lprobust grid in rows
1-5, empty below).
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261220)
n = 400
x2 = np.round(rng.uniform(0.0, 10.0, n), 4)
assert len(np.unique(x2)) == n
x = np.round(x2, 1)
y = np.round(np.sin(x2) + 0.15 * x2 + rng.normal(0.0, 0.35, n), 5)
y[[30, 170, 310]] += np.array([4.0, -5.0, 6.0])  # outliers: robustness passes
b = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(x2 - 5.0) / 1.5))).astype(int)
g = np.round(rng.gamma(2.0, 3.0, n), 3)
c = np.full(n, np.nan)
c[:5] = [1.0, 2.5, 5.0, 7.5, 9.0]
df = pd.DataFrame({"x": x, "x2": x2, "y": y, "b": b, "g": g, "c": c})
df.to_csv(Path(__file__).with_name("nonpar1_smooth.csv"), index=False)
