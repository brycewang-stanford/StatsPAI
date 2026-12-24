"""Panels that isolate three standard errors of R's DIDmultiplegtSTAT.

``core`` units keep or raise a continuous treatment. ``down`` units lower it
in every period, so ``switchers = "up"`` leaves them out of every period;
``far`` units raise it from far above any stayer, so ``noextrapolation``
leaves them out. ``disc`` units hold integer treatments, and ``moved`` units
change theirs between periods 1 and 2, so the placebo at period 3 cannot use
them. An estimate that uses none of the added units should not become more
precise because they are in the file.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261224)
rows = []


def add(kind, start, steps):
    g = len(rows)
    d = np.concatenate([[start], start + np.cumsum(steps)])
    t = np.arange(1, len(d) + 1)
    y = rng.normal() + 0.4 * t + d + 0.3 * d * rng.normal() + rng.normal(size=len(d))
    rows.append(
        pd.DataFrame({"kind": kind, "g": g, "t": t, "d": d.round(6), "y": y.round(6)})
    )


for _ in range(150):
    s = np.where(rng.random(3) < 0.4, rng.uniform(0.5, 1.5, 3), 0.0)
    add("core", rng.uniform(0, 2), s)
for _ in range(300):
    add("down", rng.uniform(3, 5), -rng.uniform(0.2, 0.6, 3))
for _ in range(300):
    add("far", rng.uniform(20, 22), rng.uniform(0.5, 1.5, 3))
for _ in range(160):
    add("disc", rng.integers(0, 3), [0, rng.integers(-1, 2) * (rng.random() < 0.6)])
for _ in range(300):
    add("moved", rng.integers(0, 3), [1, rng.integers(0, 2)])
out = Path(__file__).with_name("side_s1_stat.csv")
pd.concat(rows).to_csv(out, index=False)
