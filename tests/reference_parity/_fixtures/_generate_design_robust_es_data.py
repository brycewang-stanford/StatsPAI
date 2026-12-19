"""Write ``design_robust_es_data.csv`` for the TWFE event-study comparison.

150 units in 30 clusters over 10 periods; cohorts first treated at 4, 6 and
8 plus never-treated units (``g = 0``); effects that grow with exposure and
differ by cohort. ``keep`` marks the rows of an unbalanced subsample (about
one row in seven removed at random), so the balanced and the unbalanced
comparison read the same file.

Run once: ``python _generate_design_robust_es_data.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261220)
n_units, n_periods = 150, 10
rows = []
for i in range(n_units):
    g = (4, 6, 8, 0)[i % 4]
    st = i // 5
    a = rng.normal()
    for t in range(1, n_periods + 1):
        k = t - g
        effect = (0.5 + 0.25 * k + 0.1 * (g == 4)) if (g > 0 and k >= 0) else 0.0
        y = a + 0.3 * t + 0.05 * st * t / n_periods + effect + rng.normal()
        rows.append((i + 1, st + 1, t, g, y, int(rng.uniform() > 0.14)))
out = pd.DataFrame(rows, columns=["id", "st", "t", "g", "y", "keep"])
out.to_csv(
    Path(__file__).with_name("design_robust_es_data.csv"),
    index=False,
    float_format="%.17g",
)
