"""Data of ``test_opt27_glm_edge_Stata_parity.py``: ``opt27_glm_edge.csv``.

Five samples of 60 rows whose maximum lies inside the range of the family but
close to its edge, where Fisher scoring needs more than 100 iterations. The
seeds are the first of a search for such samples.

    python _generate_opt27_glm_edge_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

SEEDS = {
    "poisson_identity": 5,
    "binomial_log": 26,
    "gamma_power2": 5,
    "binomial_identity": 89,
    "igaussian_identity": 286,
}


def sample(case: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=60).round(3)
    x2 = rng.gamma(2, 0.5, 60).round(3)
    if case.startswith("binomial"):
        eta = 0.35 + 0.08 * x1 + 0.03 * x2
        if case == "binomial_log":
            eta = np.exp(-1.1 + 0.15 * x1 + 0.03 * x2)
        y = (rng.uniform(size=60) < eta.clip(0.02, 0.98)).astype(float)
    else:
        mu = np.maximum(2.2 + 0.5 * x1 - 0.25 * x2, 0.15)
        if case == "poisson_identity":
            y = rng.poisson(mu).astype(float)
        elif case == "gamma_power2":
            y = rng.gamma(2, mu / 2).round(4)
        else:
            y = rng.wald(mu, 3).round(4)
    return pd.DataFrame({"case": case, "y": y, "x1": x1, "x2": x2})


if __name__ == "__main__":
    pd.concat([sample(c, s) for c, s in SEEDS.items()]).to_csv(
        pathlib.Path(__file__).with_name("opt27_glm_edge.csv"),
        index=False,
        lineterminator="\n",
    )
