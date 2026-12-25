"""Designs with two nearly proportional columns, for ``near_collinear_*.json``.

``z = x + eps * noise`` for a range of ``eps`` and of the mean of ``x``, and a
column stored in single precision next to its double-precision original.
Run this first, then ``_generate_near_collinear_R.R`` and
``_generate_near_collinear_Stata.do`` from the same folder.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(20261225)
n = 80
frames = []
for mean in (0, 50):
    for eps in (1e-3, 1e-4, 6e-5, 1e-5, 1e-6, 1e-7, 1e-8):
        x = mean + rng.normal(size=n)
        z = x + eps * rng.normal(size=n)
        frames.append((f"m{mean}_e{eps:g}", x, z))
x = rng.normal(50, 3, n)
frames.append(("single", x, x.astype("float32").astype(float)))
out = []
for case, x, z in frames:
    w = rng.normal(size=n)
    y = 1 + x + w + rng.normal(size=n)
    out.append(pd.DataFrame({"case": case, "y": y, "x": x, "z": z, "w": w}))
pd.concat(out).to_csv(HERE / "near_collinear.csv", index=False, float_format="%.17g")
