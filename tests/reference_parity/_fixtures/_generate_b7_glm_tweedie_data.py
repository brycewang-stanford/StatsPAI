"""Synthetic compound Poisson-gamma outcome for the b7 Tweedie references.

    python _generate_b7_glm_tweedie_data.py   # writes b7_glm_tweedie_data.csv

``tw`` has variance ``0.8 mu^1.6``; ``wt`` are prior weights; ``prop`` is a
proportion strictly inside (0, 1).
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(160)
n = 300
x1 = rng.normal(size=n).round(6)
x2 = (rng.random(n) < 0.4).astype(int)
mu = np.exp(0.7 + 0.4 * x1 - 0.5 * x2)
p, phi = 1.6, 0.8
lam = mu ** (2 - p) / (phi * (2 - p))
count = rng.poisson(lam)
tw = np.zeros(n)
pos = count > 0
tw[pos] = rng.gamma(count[pos] * (2 - p) / (p - 1), phi * (p - 1) * mu[pos] ** (p - 1))
m = 1 / (1 + np.exp(0.3 - 0.6 * x1))
prop = np.clip(rng.beta(4 * m, 4 * (1 - m)), 1e-4, 1 - 1e-4)
pd.DataFrame(
    {
        "x1": x1,
        "x2": x2,
        "tw": tw.round(8),
        "wt": rng.integers(1, 4, n),
        "prop": prop.round(8),
    }
).to_csv(Path(__file__).with_name("b7_glm_tweedie_data.csv"), index=False)
