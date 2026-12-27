"""Cluster draws of the StatsPAI bootstraps, for the R scripts to replay.

``numpy.random.default_rng(seed).choice(G, G)`` per replicate, the clusters in
the order in which they first appear among the rows with an outcome and a
covariate. Written before R runs:

    python tests/reference_parity/_fixtures/_generate_opt27_did_draws.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

FX = Path(__file__).parent
d = pd.read_csv(FX / "opt27_did_panel.csv").dropna(subset=["y", "x1"])
labels = pd.unique(d["state"])
rng = np.random.default_rng(11)
draws = [
    labels[rng.choice(len(labels), size=len(labels), replace=True)].tolist()
    for _ in range(25)
]
(FX / "opt27_did_draws.json").write_text(
    json.dumps({"seed": 11, "cluster": "state", "draws": draws}) + "\n",
    encoding="utf-8",
)
