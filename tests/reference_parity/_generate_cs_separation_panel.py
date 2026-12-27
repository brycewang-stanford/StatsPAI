"""Data of test_cs_separation_parity.py (seeded; run from the repository root).

Cohort 4 is the one the covariates treat badly: ``separated`` puts all of it
above every other unit, ``one_treated_apart`` marks five of its units with a
trait nobody else has. Under ``controls_apart`` the whole cohort has a trait
that only some of the comparison units share, which harms nothing.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261227)
g = np.r_[np.full(30, 3), np.full(12, 4), np.full(25, 5), np.zeros(60, int)]
n = len(g)
x = rng.normal(size=n)
separated = rng.normal(size=n)
separated[g == 4] = 6 + rng.uniform(size=12)
one = np.zeros(n)
one[np.flatnonzero(g == 4)[:5]] = 1
controls = np.where(g == 4, 1.0, rng.binomial(1, 0.6, n))
w = rng.uniform(0.5, 2, n)
alpha = rng.normal(size=n)
rows = []
for t in range(1, 7):
    y = alpha + 0.3 * t + 0.2 * x * t + 0.05 * separated * t + 0.1 * controls * t
    y += (g > 0) * (t >= g) * 1.0 + rng.normal(scale=0.5, size=n)
    rows.append(
        pd.DataFrame(
            {
                "id": np.arange(1, n + 1),
                "t": t,
                "g": g,
                "x": x,
                "separated": separated,
                "one_treated_apart": one,
                "controls_apart": controls,
                "w": w,
                "y": y,
            }
        )
    )
pd.concat(rows).round(10).to_csv(
    "tests/reference_parity/_fixtures/cs_separation_panel.csv", index=False
)
