"""Panel for ``_generate_opt27_synth.R``: 18 units with gaps in their ids, 16
periods, one unit treated from period 12, donors with missing cells, and two
covariates that move with the level of the units."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261227)
N, T, START = 18, 16, 12
ids = 5 + 3 * np.arange(N) + (np.arange(N) > 9) * 40
load, factor = rng.normal(size=(N, 2)), np.cumsum(rng.normal(size=(T, 2)), axis=0)
level = rng.normal(20, 4, N)
x1 = 0.3 * level[:, None] + rng.normal(size=(N, T))
x2 = 100 * rng.uniform(size=(N, T)) + 10 * np.arange(T)
y = level[:, None] + 0.4 * np.arange(T) + load @ factor.T
y = y + 1.5 * x1 - 0.02 * x2 + rng.normal(0, 0.5, (N, T))
y[7, START - 1 :] += 3.0
d = pd.DataFrame(
    {
        "unit": np.repeat(ids, T),
        "time": np.tile(np.arange(1, T + 1), N),
        "y": y.ravel(),
        "x1": x1.ravel(),
        "x2": x2.ravel(),
    }
)
d["d"] = ((d.unit == ids[7]) & (d.time >= START)).astype(int)
gap = (d.unit != ids[7]) & (rng.uniform(size=len(d)) < 0.05)
d.loc[~gap].to_csv(
    Path(__file__).parent / "opt27_synth_panel.csv", index=False, float_format="%.17g"
)
