"""Data for the survival option parity (``scope_surv_data.csv``).

Durations are rounded to a 0.5 grid, so every tie rule gives its own number;
``entry`` is a delayed entry time (0 for a third of the rows), ``fw`` an
integer weight, ``pw`` a real one, ``cl`` 30 clusters, ``st`` 3 strata.
"""

import pathlib

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261223)
n = 400
cl = rng.integers(1, 31, n)
x1 = rng.normal(size=n)
x2 = (rng.uniform(size=n) < 0.45).astype(int)
st = rng.integers(1, 4, n)
u = rng.normal(scale=0.4, size=30)[cl - 1]
scale = np.exp(1.6 - 0.35 * x1 + 0.4 * x2 + 0.15 * st + u)
t = scale * rng.weibull(1.3, n)
c = rng.exponential(12.0, n)
time = np.maximum(np.ceil(np.minimum(t, c) * 2) / 2, 0.5)
entry = np.where(
    rng.uniform(size=n) < 1 / 3, 0.0, np.floor(time * rng.uniform(0, 0.6, n) * 4) / 4
)
d = pd.DataFrame(
    {
        "id": np.arange(1, n + 1),
        "time": time,
        "event": (t <= c).astype(int),
        "entry": entry,
        "x1": x1.round(6),
        "x2": x2,
        "st": st,
        "cl": cl,
        "fw": rng.integers(1, 4, n),
        "pw": rng.uniform(0.4, 2.6, n).round(4),
    }
)
d.to_csv(pathlib.Path(__file__).with_name("scope_surv_data.csv"), index=False)
