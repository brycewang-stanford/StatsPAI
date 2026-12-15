"""Synthetic data for the ``sp.drdid`` cluster and three-cell fixtures.

Writes ``drdid_rc_cluster.csv`` (repeated cross-sections, 60 clusters) and
``drdid_panel_cluster.csv`` (600 units in two periods, 50 clusters). Run
from this folder, then run ``_generate_drdid_cluster_Stata.do`` and
``_generate_drdid_cells_R.R``.
"""

import numpy as np
import pandas as pd


def expit(v):
    return 1.0 / (1.0 + np.exp(-v))


rng = np.random.default_rng(5)
n = 1200
cl = np.repeat(np.arange(60), 20)
ce = rng.normal(0, 0.4, 60)[cl]
x1 = rng.normal(size=n).round(4)
x2 = (rng.uniform(size=n) < 0.4).astype(int)
t = (rng.uniform(size=n) < expit(0.2 * x1)).astype(int)
d = (rng.uniform(size=n) < expit(0.8 * x1 - 0.5 * x2 + 0.3 * t * x1 + ce)).astype(int)
y = 1 + x1 + 0.5 * x2 + 0.4 * t + 0.3 * t * x1 + 0.8 * d
y = (y + d * t * (1 + 0.2 * x1) + ce * t + rng.normal(size=n)).round(4)
pd.DataFrame(dict(y=y, d=d, t=t, x1=x1, x2=x2, cl=cl)).to_csv(
    "drdid_rc_cluster.csv", index=False
)

rng = np.random.default_rng(8)
n = 600
cl = rng.integers(0, 50, n)
ce = rng.normal(0, 0.6, 50)
x = rng.normal(size=n).round(4)
d = (rng.uniform(size=n) < expit(0.5 * x - 0.3 + ce[cl])).astype(int)
a = rng.normal(size=n)
rows = []
for post in (0, 1):
    y = 1 + x + a + post * (0.3 + 0.4 * x + 0.7 * d + ce[cl])
    y = (y + 0.7 * rng.normal(size=n)).round(4)
    rows.append(pd.DataFrame(dict(id=np.arange(n), post=post, y=y, d=d, x=x, cl=cl)))
pd.concat(rows).sort_values(["id", "post"]).to_csv(
    "drdid_panel_cluster.csv", index=False
)
