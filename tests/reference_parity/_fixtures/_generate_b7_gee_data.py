"""Synthetic unbalanced panel for the b7 GEE references: 90 clusters of 3 to
8 periods with an AR(2) error, a continuous (``yc``) and a count (``yn``)
outcome. ``bal`` marks a balanced 5-period subset.

    python _generate_b7_gee_data.py      # writes b7_gee_data.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(77)
rows = []
for g in range(90):
    e = [0.0, 0.0]
    for t in range(int(rng.integers(3, 9))):
        z = 0.45 * e[-1] + 0.3 * e[-2] + rng.normal(scale=0.6)
        e.append(z)
        x1 = rng.normal()
        x2 = float(g % 2)
        mu = np.exp(0.6 + 0.3 * x1 - 0.2 * x2 + 0.5 * z)
        expo = round(1 + rng.random() * 2, 6)
        yc = 1 + 0.5 * x1 - 0.4 * x2 + z
        rows.append((g + 1, t + 1, x1, x2, expo, yc, rng.poisson(mu)))
d = pd.DataFrame(rows, columns=["id", "t", "x1", "x2", "expo", "yc", "yn"])
d["x1"] = d.x1.round(6)
d["yc"] = d.yc.round(6)
periods = d.groupby("id").t.transform("max")
d["bal"] = ((periods >= 5) & (d.t <= 5)).astype(int)
d.to_csv(Path(__file__).with_name("b7_gee_data.csv"), index=False)
