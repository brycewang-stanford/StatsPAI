"""Two designs in which maximum-likelihood factor analysis has a Heywood case
and several local maxima: ``factor_heywood_data.csv`` (column ``design``).

The seeds were picked so that R factanal's own starting point ends at an
inferior maximum.
"""

from pathlib import Path

import numpy as np
import pandas as pd

L = np.zeros((7, 2))
L[:4, 0] = [0.95, 0.6, 0.5, 0.4]
L[3:, 1] = [0.3, 0.9, 0.5, 0.5]
spread = np.sqrt(np.clip(1 - (L**2).sum(axis=1), 0.05, 1))
frames = []
for seed in (61, 107):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(80, 2)) @ L.T + rng.normal(size=(80, 7)) * spread
    frame = pd.DataFrame(x.round(3), columns=[f"x{i + 1}" for i in range(7)])
    frames.append(frame.assign(design=seed))
pd.concat(frames).to_csv(Path(__file__).parent / "factor_heywood_data.csv", index=False)
