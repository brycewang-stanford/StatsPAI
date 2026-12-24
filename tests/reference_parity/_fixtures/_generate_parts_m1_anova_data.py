"""Data for test_parts_m1_anova_parity.py: three factors with empty cells.

python tests/reference_parity/_fixtures/_generate_parts_m1_anova_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

g = np.random.default_rng(3)
n = 70
d = pd.DataFrame(
    {
        "a": g.integers(1, 4, n),
        "b": g.integers(1, 3, n),
        "c": g.integers(1, 4, n),
        "x": g.normal(size=n).round(4),
    }
)
d["y"] = d.a * 0.3 + d.b * 0.5 + d.c * 0.2 * (d.a == 2) + d.x + g.normal(size=n)
d["y"] = d.y.round(4)
d["w"] = g.uniform(0.5, 2, n).round(3)
d = d[~((d.a == 3) & (d.b == 1))]
d = d[~((d.b == 2) & (d.c == 3) & (d.a == 1))]
d.to_csv(Path(__file__).parent / "parts_m1_anova.csv", index=False)
