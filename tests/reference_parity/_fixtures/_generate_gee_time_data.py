"""Unbalanced panels for the time alignment of ``sp.gee``.

Writes ``gee_time_data.csv``: 120 units over six periods, four samples.

* ``late``: units that enter in period 3, leave before period 6 or skip
  periods (interior gaps), and a few units seen once;
* ``biennial``: late entry, periods two years apart;
* ``holes``: no unit observed in both of the first two periods.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
rows = []
for g in range(1, 121):
    a = rng.normal()
    for t in range(1, 7):
        x, e = rng.normal(size=2)
        rows.append((g, t, x, 1 + 0.5 * x + 0.6 * a * (t <= 3) + 0.8 * e, a))
d = pd.DataFrame(rows, columns=["id", "t", "x", "y", "a"])
d["c"] = rng.poisson(np.exp(0.2 + 0.3 * d.x + 0.4 * d.a))
d = d.drop(columns="a").round({"x": 6, "y": 6})
g, t = d.id, d.t
late = (g % 3 == 1) & (t <= 2)
gap = ((g % 5 == 2) & (t == 3)) | ((g % 7 == 3) & t.isin([3, 4]))
early = (g % 4 == 0) & (t == 6)
once = (g >= 117) & (t != 4)
never = ((g % 2 == 0) & (t == 1)) | ((g % 2 == 1) & (t == 2))
parts = {
    "late": d[~(late | gap | early | once)],
    "biennial": d[~late].assign(t=lambda q: 1990 + 2 * q.t),
    "holes": d[~never],
}
out = pd.concat([p.assign(sample=k) for k, p in parts.items()])
out.to_csv(Path(__file__).parent / "gee_time_data.csv", index=False)
