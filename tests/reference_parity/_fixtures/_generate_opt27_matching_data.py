"""Inputs of ``_generate_opt27_matching.R``, run from the repository root:
a sample whose level ``a`` has fewer controls than treated units, and the
cross-validation folds ``sp.residual_balance`` draws with ``random_state=0``."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

FX = Path(__file__).parent
rng = np.random.default_rng(27)
z = np.r_[np.ones(14, int), np.zeros(30, int)]
g = np.r_[np.repeat(["a", "b", "c"], [7, 4, 3]), np.repeat(["a", "b", "c"], [4, 12, 14])]
x = np.round(rng.normal(size=44) + 0.6 * z, 2)
pd.DataFrame({"z": z, "x": x, "g": g}).to_csv(
    FX / "opt27_matching_nearfine.csv", index=False
)

arm = pd.read_csv(FX / "residual_balance_data.csv")["W"].to_numpy()
fold = np.empty(len(arm), int)
for w in (0, 1):
    rows = np.flatnonzero(arm == w)
    split = KFold(n_splits=10, shuffle=True, random_state=0).split(rows)
    for k, (_, held) in enumerate(split):
        fold[rows[held]] = k
pd.DataFrame({"fold": fold}).to_csv(FX / "opt27_matching_folds.csv", index=False)
