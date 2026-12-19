"""Data for the sp.didregress reference on mpdta.

``sp.datasets.mpdta()`` (500 counties, 2003-2007) with ``d = 1`` from a
county's first treated year on and a deterministic covariate
``x = sin(0.37 county + 1.3 year)``, rounded to ten decimals so both sides
read the same value.

    python tests/reference_parity/_fixtures/_generate_didregress_mpdta_data.py
"""

from pathlib import Path

import numpy as np

import statspai as sp

df = sp.datasets.mpdta()[  # the simulated replica bundled with StatsPAI
    ["countyreal", "year", "lemp", "first_treat"]
].copy()
df["d"] = ((df.first_treat > 0) & (df.year >= df.first_treat)).astype(int)
df["x"] = np.round(np.sin(df.countyreal * 0.37 + df.year * 1.3), 10)
df = df.sort_values(["countyreal", "year"]).reset_index(drop=True)
df.to_csv(Path(__file__).with_name("didregress_mpdta.csv"), index=False)
print(df.shape, df.first_treat.value_counts().sort_index().to_dict())
