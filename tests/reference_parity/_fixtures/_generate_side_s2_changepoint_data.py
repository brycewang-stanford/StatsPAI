"""Write ``side_s2_changepoint.csv``: one count and one binary series, each
with a single break, read by StatsPAI and by the Stata generator."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261224)
t = np.arange(1, 61)
events = rng.poisson(np.where(t < 34, 3.0, 1.6))
hit = rng.binomial(1, np.where(t < 26, 0.75, 0.3))
pd.DataFrame({"t": t, "events": events, "hit": hit}).to_csv(
    Path(__file__).with_name("side_s2_changepoint.csv"), index=False
)
