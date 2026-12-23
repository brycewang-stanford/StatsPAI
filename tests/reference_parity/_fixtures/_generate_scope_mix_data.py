"""Data for the multilevel option parity (``scope_mix_data.csv``).

40 schools in 10 regions, three classes per school, unbalanced; ``rater``
crosses the schools. ``y`` is Gaussian with a random slope of ``x``, ``yb``
binary, ``k`` successes out of ``m`` trials.
"""

import pathlib

import numpy as np
import pandas as pd

rng = np.random.default_rng(1223)
rows = []
su = rng.multivariate_normal([0, 0], [[0.6, 0.12], [0.12, 0.25]], 40)
cu = rng.normal(scale=0.5, size=(40, 3))
ru = rng.normal(scale=0.4, size=8)
bu = rng.normal(scale=0.8, size=40)
bs = rng.normal(scale=0.9, size=40)
for s in range(40):
    z = rng.normal()
    for c in range(3):
        for _ in range(int(rng.integers(3, 9))):
            x, r, m = rng.normal(), int(rng.integers(8)), int(rng.integers(1, 7))
            y = 1 + (0.5 + su[s, 1]) * x - 0.3 * z + su[s, 0] + cu[s, c] + ru[r]
            eta = -0.3 + (0.7 + bs[s]) * x + 0.4 * z + bu[s]
            p = 1 / (1 + np.exp(-eta))
            rows.append(
                (s + 1, 10 * s + c + 1, s // 4 + 1, r + 1, round(x, 6), round(z, 6))
                + (round(y + rng.normal(), 6), int(rng.uniform() < p))
                + (m, int(rng.binomial(m, p)))
            )
cols = ["sch", "cls", "reg", "rater", "x", "z", "y", "yb", "m", "k"]
pd.DataFrame(rows, columns=cols).to_csv(
    pathlib.Path(__file__).with_name("scope_mix_data.csv"), index=False
)
