"""StatsPAI side of the causal survival forest seed study (T3).

Plan, margins and seeds: ``test_causal_survival_forest_seed_mc_equivalence.py``
(written before this script was run). Fixed data, 200 seeds
``1000 + 100000 k`` per target, defaults, horizon 1.5. About 15 minutes on
one core. Writes ``csf_seed_mc_py.json``.

    PYTHONPATH=src python tests/reference_parity/_fixtures/_generate_csf_seed_mc_py.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent
K_SEEDS = 200
POINTS = np.zeros((5, 5))
POINTS[1, 0], POINTS[2, 0], POINTS[3, 1], POINTS[4, 1] = 1.0, -1.0, 1.0, -1.0


def main() -> None:
    warnings.simplefilter("ignore")
    data = pd.read_csv(HERE / "grf_family_stat_data.csv", float_precision="round_trip")
    d = data[data.design == "csf"].iloc[:1000]
    X = d[[f"x{j}" for j in range(1, 6)]].to_numpy()
    out: dict = {"meta": {"statspai": sp.__version__, "python": sys.version.split()[0]}}
    for target in ("RMST", "survival_probability"):
        runs = []
        for k in range(1, K_SEEDS + 1):
            seed = 1000 + 100_000 * k
            fit = sp.causal_survival_forest(
                time=d.Y,
                event=d.D,
                treat=d.W,
                covariates=X,
                horizon=1.5,
                target=target,
                random_state=seed,
            )
            runs.append(
                {
                    "seed": seed,
                    "ate": float(fit.ate),
                    "ate_se": float(fit.se),
                    "points": np.ravel(fit.predict(POINTS)).astype(float).tolist(),
                }
            )
        out[target] = runs
        print(target, "done", flush=True)
    (HERE / "csf_seed_mc_py.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
