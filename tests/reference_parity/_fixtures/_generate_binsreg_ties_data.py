"""Data for the Stata bin-rule check of ``sp.binscatter(ties='stata')``.

``x`` at five scales, ``y`` and one control. The rule turns on the last
bits of ``x``, so the columns are written with 17 significant digits.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261214)
n = 700
z = rng.normal(size=n)
df = pd.DataFrame(
    {
        "unit": rng.uniform(size=n),
        "normal": z,
        "large": 5000 + 1234.5 * rng.normal(size=n),
        "small": 1e-5 * rng.exponential(size=n),
        "coarse": np.round(rng.normal(50, 9, n), 1),
    }
)
df["w"] = 0.5 * z + rng.normal(size=n)
df["y"] = np.sin(z) + 0.3 * df["w"] + rng.normal(size=n)
df.to_csv("binsreg_ties.csv", index=False, float_format="%.17g")
