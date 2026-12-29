"""Data for the coverage-error plug-in (sp.lpbwselect_ce_dpi).

Run from this directory: ``python _generate_ce_dpi_data.py``. Writes
``ce_dpi_data.csv``: 500 rows in random order, skewed heteroskedastic noise
with a cluster component, an ``x`` with ties (``xt``), an outcome with holes
(``ym``) and a string cluster id with holes (``gm``).
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261229)
n = 500
x = 2.0 * rng.beta(0.9, 1.1, n)
group = rng.integers(0, 40, n)
noise = (0.25 + 0.2 * x) * (rng.chisquare(4, n) - 4) / np.sqrt(8)
y = np.sin(2.5 * x) + 0.4 * x**2 + noise + rng.normal(0, 0.12, 40)[group]
g = pd.Series([f"c{k:02d}" for k in group])
ym = pd.Series(y.copy())
ym[rng.choice(n, 11, replace=False)] = np.nan
gm = g.copy()
gm[rng.choice(n, 9, replace=False)] = np.nan
pd.DataFrame(
    {"x": x, "xt": np.round(20 * x) / 20, "y": y, "ym": ym, "g": g, "gm": gm}
).to_csv("ce_dpi_data.csv", index=False, float_format="%.17g")
