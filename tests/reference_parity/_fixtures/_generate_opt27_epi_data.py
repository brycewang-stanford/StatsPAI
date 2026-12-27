"""Survival data of ``_generate_opt27_epi.R``: 300 persons in 150 households,
up to 12 periods of follow-up."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(2727)
n, periods = 300, 12
house = np.repeat(np.arange(n // 2), 2)
a = rng.integers(0, 2, n)
frailty = rng.normal(0, 0.8, n // 2)[house]
hazard = 1 / (1 + np.exp(2.4 - 0.5 * a - frailty))
event_at = rng.geometric(hazard)
censored_at = rng.integers(3, periods + 1, n)
pd.DataFrame(
    {
        "person": np.arange(n),
        "house": house,
        "a": a,
        "dur": np.minimum(event_at, censored_at),
        "event": (event_at <= censored_at).astype(int),
    }
).to_csv(Path(__file__).parent / "opt27_gsurv.csv", index=False)
