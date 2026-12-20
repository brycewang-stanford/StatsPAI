"""StatsPAI side of the ``sp.qcount`` seed study. Plan and margins:
``test_qcount_seed_mc_equivalence.py`` (written before this script was run).
Writes ``qcount_seed_mc_py.json``: per quantile 30 rows of (constant, x1, x2)
coefficients and standard errors.

    python tests/reference_parity/_fixtures/_generate_qcount_seed_mc_py.py [2]

The argument ``2`` runs the second study.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent
NAMES = ["Intercept", "x1", "x2"]


def study(first: int, last: int, name: str) -> None:
    data = pd.read_csv(HERE / "b7_count_data.csv")
    out: dict = {"statspai": sp.__version__}
    for q in (25, 50, 75, 90):
        rows = []
        for k in range(first, last + 1):
            fit = sp.qcount(
                "y ~ x1 + x2",
                data=data,
                quantile=q / 100,
                reps=200,
                seed=1000 + 100_000 * k,
            )
            rows.append(fit.params[NAMES].tolist() + fit.std_errors[NAMES].tolist())
        out[f"q{q}"] = rows
    (HERE / name).write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["2"]:
        study(31, 180, "qcount_seed_mc2_py.json")
    else:
        study(1, 30, "qcount_seed_mc_py.json")
