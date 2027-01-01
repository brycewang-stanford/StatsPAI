"""Panel behind ``csdid2_Stata_cases.csv`` / ``csdid2_Stata.csv``.

Synthetic, seed 3. 240 units over six periods with gaps (2001, 2002, 2003,
2005, 2006, 2008). Cohorts: never treated (g = 0), treated from the first
period (2001), 2003, 2005, 2006, and 2009, which is after the last period.
``gm`` is ``g`` with some units missing, ``w`` a weight constant within units,
``c`` a cluster of six units, ``x4`` a rescaled ``x``. ``held`` marks the rows
of the unbalanced sample.

    python tests/reference_parity/_fixtures/_generate_csdid2_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
n, periods = 240, [2001, 2002, 2003, 2005, 2006, 2008]
g = rng.choice(
    [0, 2001, 2003, 2005, 2006, 2009], n, p=[0.35, 0.06, 0.17, 0.2, 0.14, 0.08]
)
x = rng.normal(size=n) + 1.1 * (g > 0)
z = rng.normal(size=n)
a = rng.normal(size=n)
rows = [
    (
        i,
        t,
        g[i],
        x[i] + 0.1 * k * z[i],
        z[i],
        i % 40,
        a[i]
        + 0.3 * k
        + 0.5 * x[i] * k / 3
        + (0 < g[i] <= t) * (1 + 0.2 * k)
        + rng.normal(),
    )
    for i in range(n)
    for k, t in enumerate(periods)
]
df = pd.DataFrame(rows, columns=["id", "t", "g", "x", "z", "c", "y"])
df["gm"] = df["g"].where(~df["id"].isin(range(0, n, 17)))
df["w"] = np.exp(0.3 * df["z"])
df["x4"] = 3 * df["x"]
held = np.zeros(len(df), dtype=int)
held[rng.choice(len(df), len(df) - 70, replace=False)] = 1
df["held"] = held
df.round(6).to_csv(
    Path(__file__).with_name("csdid2_panel.csv"), index=False, lineterminator="\n"
)
