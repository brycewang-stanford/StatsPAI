"""Two-period panel for the sp.overlap_weighted_did reference.

400 units observed before and after. Treatment depends on two covariates
through a logit; the outcome trend depends on the first covariate, so an
unweighted 2x2 DiD is biased and the weighting matters. The effect is
heterogeneous (1 + 0.5 x1), so the overlap-weighted effect is its own
number, not the ATT. Propensity scores stay inside (0.05, 0.95), away from
the [0.02, 0.98] clip.

    python tests/reference_parity/_fixtures/_generate_overlap_did_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261220)
n = 400
x1 = rng.uniform(-1.5, 1.5, size=n)
x2 = rng.binomial(1, 0.4, size=n).astype(float)
e = 1.0 / (1.0 + np.exp(-(0.2 + 1.1 * x1 - 0.6 * x2)))
treat = rng.binomial(1, e)
unit = rng.normal(size=n)
y0 = 1.0 + unit + 0.5 * x1 + rng.normal(scale=0.5, size=n)
y1 = (
    y0
    + 0.3
    + 0.8 * x1
    - 0.4 * x2
    + treat * (1.0 + 0.5 * x1)
    + rng.normal(scale=0.5, size=n)
)
ids = np.arange(1, n + 1)
out = pd.DataFrame(
    {
        "id": np.tile(ids, 2),
        "post": np.repeat([0, 1], n),
        "treat": np.tile(treat, 2),
        "x1": np.tile(np.round(x1, 10), 2),
        "x2": np.tile(x2.astype(int), 2),
        "y": np.round(np.concatenate([y0, y1]), 10),
    }
)
out.to_csv(Path(__file__).with_name("overlap_did_panel.csv"), index=False)
print(out.shape, int(treat.sum()), float(e.min()), float(e.max()))
