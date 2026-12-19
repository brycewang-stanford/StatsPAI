"""Summary statistics for the ``sp.mr_clust`` screen against R ``mrclust``.

60 variants in three well-separated groups of 20 with causal ratios 0,
0.5 and -0.4.

    python tests/reference_parity/_fixtures/_generate_mr_clust_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "mr_clust_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 60
    bx = rng.uniform(0.08, 0.3, n)
    bxse = rng.uniform(0.005, 0.01, n)
    byse = rng.uniform(0.004, 0.008, n)
    ratio = np.repeat([0.0, 0.5, -0.4], 20)
    by = ratio * bx + rng.normal(0.0, byse)
    pd.DataFrame({"bx": bx, "by": by, "bxse": bxse, "byse": byse}).to_csv(
        OUT, index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
