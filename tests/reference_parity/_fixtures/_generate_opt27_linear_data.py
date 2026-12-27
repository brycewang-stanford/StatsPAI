"""Data of ``test_opt27_linear_R_parity.py``: ``opt27_linear.csv``.

420 rows in 30 unequal clusters whose ids are not consecutive, a treatment
that depends on the covariates and varies within clusters, a group with three
levels, missing values in the covariate, the outcome, the group and the
weight, and a target sample (``s == 0``) for the transported effect.

    python _generate_opt27_linear_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261227)
n = 420
size = np.arange(5.0, 35.0)
code = np.sort(rng.choice(30, size=n, p=size / size.sum()))
u = rng.normal(size=30)[code]
d = pd.DataFrame({"i": np.arange(n), "g": code * 11 + 4})
d["x1"] = rng.normal(size=n) + 0.4 * u
d["x2"] = rng.gamma(2.0, 0.5, n)
d["p"] = 1 / (1 + np.exp(-(0.2 + 0.7 * d["x1"] - 0.4 * d["x2"])))
d["t"] = (rng.uniform(size=n) < d["p"]).astype(int)
d["grp"] = np.where(
    d["t"] == 1, "treated", np.where(rng.uniform(size=n) < 0.5, "a", "b")
)
d["block"] = rng.integers(1, 9, n)
d["y"] = 1 + 0.6 * d["t"] + 0.5 * d["x1"] - 0.3 * d["x2"] + 0.6 * u + rng.normal(size=n)
d["pre"] = 0.7 * d["y"] + rng.normal(size=n) + 0.3 * u
d["pos"] = np.exp(0.4 * d["y"])
d["cnt"] = rng.poisson(np.exp(0.3 + 0.3 * d["x1"] + 0.2 * u))
d["w"] = rng.uniform(0.4, 2.5, n)
d["s"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.6 * d["x1"]))).astype(int)
for col, rows in (("x2", 9), ("y", 7), ("grp", 6), ("w", 5)):
    d.loc[rng.choice(n, rows, replace=False), col] = np.nan
# The cross-fitting folds that sp.aipw (f5, f3) and sp.ipw (r5, r3) draw on the
# 404 complete rows, one uniform draw per row from the NumPy generator each of
# them uses, so that R can fit the same nuisance models.
full = d[["y", "x1", "x2"]].notna().all(axis=1)
for name, seed, k in (("f5", 42, 5), ("f3", 7, 3)):
    d.loc[full, name] = np.random.default_rng(seed).choice(k, size=int(full.sum()))
    d.loc[full, "r" + name[1:]] = np.random.RandomState(seed).choice(
        k, size=int(full.sum())
    )
d.to_csv(
    pathlib.Path(__file__).with_name("opt27_linear.csv"),
    index=False,
    float_format="%.17g",
)
