"""Synthetic data of the causal-decomposition fixtures (writes
dec22_disparity.csv, 2026-12-22). Run once; R and the tests read the same
bytes.

Columns: ``g`` (1 = comparison group, 0 = reference group), baseline
covariates ``c1`` (continuous) and ``c2`` (binary), an intermediate
confounder ``s`` (depends on the group, affects mediator and outcome), the
mediator ``m`` and the outcome ``y`` (group-by-mediator interaction, a
covariate slope that differs by group so that the pooled and the
within-group definitions of the initial disparity differ). Values rounded
to six decimals.

This dataset was generated after the T3 design in
_generate_dec22_disparity_R.R (seeds, margins) was written; the
exploratory runs that shaped the implementation used a different dataset.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261222)
n = 800
c1 = rng.normal(0.0, 1.0, n)
c2 = rng.integers(0, 2, n)
g = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.4 * c1 - 0.3 * c2)))).astype(int)
s = 0.6 * g + 0.3 * c1 + rng.normal(0.0, 1.0, n)
m = 1.0 - 0.8 * g + 0.5 * c1 + 0.3 * c2 + 0.4 * s + rng.normal(0.0, 1.0, n)
y = (
    2.0
    + 0.5 * g
    + 1.0 * m
    + 0.4 * g * m
    + 0.3 * c1
    + 0.25 * g * c1
    - 0.2 * c2
    + 0.5 * s
    + rng.normal(0.0, 1.0, n)
)
df = pd.DataFrame(
    {
        "y": np.round(y, 6),
        "g": g,
        "m": np.round(m, 6),
        "s": np.round(s, 6),
        "c1": np.round(c1, 6),
        "c2": c2,
    }
)
df.to_csv(Path(__file__).with_name("dec22_disparity.csv"), index=False)
