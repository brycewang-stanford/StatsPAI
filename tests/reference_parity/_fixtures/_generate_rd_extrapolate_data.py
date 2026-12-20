"""Simulated data for the ``sp.rd_extrapolate`` family of fixtures.

``y``, ``x``, ``cutoff``: units of cutoff -0.4 and of cutoff 0.5; control
curves 0.3 apart; effect for the units of the low cutoff 1 + 0.5 x.
``w``, ``x``, ``z1``, ``z2``: a single cutoff at 0; both covariates move with
the score (``z2`` with its square), the outcome depends on the score through
them only, and the effect is 1 + z1 - 0.5 z2. Writes ``rd_extrapolate.csv``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261220)
n = 1400
x = rng.uniform(-1, 1, n)
cutoff = np.where(rng.uniform(size=n) < 0.55, -0.4, 0.5)
control = 0.4 * x - 0.5 * x**2 + 0.3 * x**3 + 0.3 * (cutoff > 0)
y = control + (x >= cutoff) * (1 + 0.5 * x) + rng.normal(0, 0.4, n)
z1 = 0.8 * x + rng.normal(0, 0.5, n)
z2 = x**2 + 0.3 * x + rng.normal(0, 0.4, n)
w = z1 - z2 + (x >= 0) * (1 + z1 - 0.5 * z2) + rng.normal(0, 0.3 + 0.3 * abs(z1), n)
pd.DataFrame({"y": y, "x": x, "cutoff": cutoff, "w": w, "z1": z1, "z2": z2}).to_csv(
    Path(__file__).with_name("rd_extrapolate.csv"), index=False, float_format="%.17g"
)
