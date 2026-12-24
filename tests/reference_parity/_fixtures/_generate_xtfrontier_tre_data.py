"""Write xtfrontier_tre.csv: the regressors of the Track A panel with an outcome
that has a unit effect, noise and row-level half-normal inefficiency.
Run from the repository root."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE.parents[1] / "r_parity" / "data" / "29_panel_sfa.csv")
rng = np.random.default_rng(5)
effect = 0.25 * rng.standard_normal(50)
noise = 0.15 * rng.standard_normal(len(d))
slack = np.abs(0.4 * rng.standard_normal(len(d)))
unit = d["unit"].astype("category").cat.codes
d["yt"] = (1 + 0.5 * d["lnk"] + 0.3 * d["lnl"] + effect[unit] + noise - slack).round(8)
d[["unit", "year", "lnk", "lnl", "yt"]].to_csv(HERE / "xtfrontier_tre.csv", index=False)
