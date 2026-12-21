"""sp side of the semiparametric_bayes T3 study.

The design (data, seeds, chain lengths, statistics, margins) is fixed in
``_generate_semiparametric_bayes_Octave.py``; this script runs
``sp.semiparametric_bayes(model='weibull')`` on the same data at the same
seeds and writes ``semiparametric_bayes_seed_mc_py.json``.

    PYTHONPATH=src python \
        tests/reference_parity/_fixtures/_generate_semiparametric_bayes_seed_mc_py.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent
SEEDS = [1000 + 100000 * k for k in range(20, 40)]
DRAWS, BURNIN = 36000, 4000


def run(seed: int, data: pd.DataFrame) -> dict:
    r = sp.semiparametric_bayes(
        "y ~ x",
        data,
        model="weibull",
        draws=DRAWS,
        burnin=BURNIN,
        seed=seed,
        baseline=False,
    )
    B = r.draws[["Intercept", "x"]].to_numpy()
    return {
        "seed": seed,
        "mean": B.mean(axis=0).tolist(),
        "sd": B.std(axis=0, ddof=1).tolist(),
    }


def main() -> None:
    data = pd.read_csv(HERE / "semiparametric_bayes_weibull_data.csv")
    rows = [run(s, data) for s in SEEDS]
    out = {
        "design": {"seeds": SEEDS, "draws": DRAWS, "burnin": BURNIN},
        "versions": {"statspai": sp.__version__, "numpy": np.__version__},
        "runs": rows,
    }
    (HERE / "semiparametric_bayes_seed_mc_py.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
