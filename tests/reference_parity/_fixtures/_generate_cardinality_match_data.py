"""Data for the ``sp.cardinality_match`` fixture (R ``designmatch``).

Eight cells. In each, 120 treated units and 60 to 100 controls whose
covariate means are shifted, so that the largest balanced set of controls
is smaller than the treated group. Treated rows come first within a cell
(``designmatch::cardmatch`` requires that order).

    python tests/reference_parity/_fixtures/_generate_cardinality_match_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "cardinality_match_data.csv"
N_CONTROL = [60, 80, 100, 60, 80, 100, 70, 90]
TOL = [0.05, 0.1, 0.1, 0.2, 0.05, 0.2, 0.15, 0.02]


def main() -> None:
    rng = np.random.default_rng(20261220)
    frames = []
    for cell, (nc, tol) in enumerate(zip(N_CONTROL, TOL), start=1):
        nt = 120
        x1 = np.r_[rng.normal(0.3, 1.0, nt), rng.normal(-0.2, 1.0, nc)]
        x2 = np.r_[rng.normal(0.0, 1.0, nt), rng.normal(0.1, 1.0, nc)]
        t = np.r_[np.ones(nt, dtype=int), np.zeros(nc, dtype=int)]
        frames.append(
            pd.DataFrame({"cell": cell, "tol": tol, "t": t, "x1": x1, "x2": x2})
        )
    pd.concat(frames, ignore_index=True).to_csv(OUT, index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
