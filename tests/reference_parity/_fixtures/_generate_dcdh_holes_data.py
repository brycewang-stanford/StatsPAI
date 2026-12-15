"""Panels with holes on which did_multiplegt_dyn leaves a group out.

Writes dcdh_holes.csv (40 groups x 9 periods, three panels). Panel 1 also has
a group whose switch date is not dated (the row before it is missing), which
the reference keeps. Run from this directory.
"""

import numpy as np
import pandas as pd

rows = []
for panel, seed, missing in ((1, 100, 0.22), (2, 519, 0.3), (3, 527, 0.3)):
    rng = np.random.default_rng(seed)
    for g in range(40):
        b = int(rng.integers(0, 3))
        F = rng.integers(3, 9)
        d = b
        a = rng.normal()
        for t in range(1, 10):
            if t == F:
                d = b + rng.choice([-1, 1])
            elif t > F and rng.random() < 0.35:
                d = b if d != b else b + 1
            if rng.random() < missing and t > 1:
                continue
            y = a + 0.2 * t + 0.5 * d + rng.normal()
            rows.append((panel, g + 1, t, d, round(y, 6)))
pd.DataFrame(rows, columns=["panel", "g", "t", "d", "y"]).to_csv(
    "dcdh_holes.csv", index=False
)
