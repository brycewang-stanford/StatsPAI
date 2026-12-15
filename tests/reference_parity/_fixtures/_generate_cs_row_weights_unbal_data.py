"""Panel for the csdid row-weight fixture: weights move over time, 12% missing.

Run from this directory; writes cs_row_weights_unbal.csv.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
rows = []
for u in range(90):
    g = [0, 2003, 2005][u % 3]
    a = rng.normal()
    for t in range(2000, 2008):
        effect = 1 + 0.2 * (t - g) if t >= g > 0 else 0.0
        y = a + 0.1 * (t - 2000) + effect + rng.normal()
        w = np.exp(rng.normal() + 0.1 * (t - 2000) * (u % 3))
        rows.append((u + 1, t, g, round(y, 6), round(w, 6)))
d = pd.DataFrame(rows, columns=["id", "year", "g", "y", "w"])
d.loc[rng.random(len(d)) < 0.12, "w"] = np.nan
d.to_csv("cs_row_weights_unbal.csv", index=False)
