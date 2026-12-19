"""Write ``fe_forest_ops.csv``: a staggered-adoption panel, 160 units x 8.

Read as the same bytes by ``_generate_fe_forest_ops_R.R`` (fixest,
didimputation, policytree) and by ``test_fe_forest_ops_parity.py``. Six
decimals, so the text parses to the same doubles in R and pandas.

``train`` marks the units ``sp.forest_policy_tree(..., random_state=3,
train_frac=0.5)`` puts in its fitting half: half of the factorised unit
codes drawn without replacement by ``numpy.random.default_rng(3)``. R cannot
reproduce NumPy's generator, so the split travels with the data; the test
fails if the function's split ever stops being this one.

Run once::

    python tests/reference_parity/_fixtures/_generate_fe_forest_ops_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_SEED = 3

rng = np.random.default_rng(20261221)
N, T = 160, 8
unit = np.repeat(np.arange(N), T)
time = np.tile(np.arange(2001, 2001 + T), N)
x1 = rng.normal(size=N)
x2 = rng.uniform(size=N)
cohort = rng.choice([0, 2004, 2005, 2006, 2007], size=N, p=[0.3, 0.2, 0.2, 0.15, 0.15])
alpha = rng.normal(size=N)
gamma = np.linspace(0, 1, T)
z = rng.normal(size=N * T)
d = ((cohort[unit] > 0) & (time >= cohort[unit])).astype(int)
tau = 0.5 + 0.8 * x1[unit] - 0.6 * (x2[unit] > 0.5)
y = (
    alpha[unit]
    + gamma[time - 2001]
    + 0.3 * z
    + d * tau
    + rng.normal(scale=0.7, size=N * T)
)
df = pd.DataFrame(
    {
        "unit": unit,
        "time": time,
        "x1": x1[unit],
        "x2": x2[unit],
        "z": z,
        "d": d,
        "y": y,
        "cohort": cohort[unit],
    }
).round(6)
df["grp"] = np.where(df["x1"] > 0, "hi", "lo")

codes = pd.factorize(df["unit"].to_numpy())[0]
groups = np.unique(codes)
train_units = np.random.default_rng(SPLIT_SEED).choice(
    groups, size=max(1, int(round(0.5 * groups.size))), replace=False
)
df["train"] = np.isin(codes, train_units).astype(int)
df.to_csv(Path(__file__).parent / "fe_forest_ops.csv", index=False)
