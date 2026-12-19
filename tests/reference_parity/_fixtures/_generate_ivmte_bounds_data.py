"""Write the data files of tests/reference_parity/test_ivmte_bounds_R_parity.py.

``ivmte_bounds_discrete.csv``: 2,000 rows, a binary outcome, a binary
treatment and an instrument ``z`` with four values (propensities 0.2, 0.4,
0.6, 0.8); ``zb = 1{z >= 2}`` is the binary instrument of the partially
identified cases.

``ivmte_bounds_continuous.csv``: 1,500 rows with a continuous instrument
``z1``, for the cases where the moments are propensity-score bins.

Both come from a threshold-crossing selection model with marginal
treatment responses that are linear in the resistance to treatment. Run
once: ``python _generate_ivmte_bounds_data.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    rng = np.random.default_rng(20261223)
    n = 2000
    z = rng.integers(0, 4, size=n)
    v = rng.uniform(size=n)
    d = (v < np.array([0.2, 0.4, 0.6, 0.8])[z]).astype(int)
    y1 = (rng.uniform(size=n) < 0.75 - 0.3 * v).astype(int)
    y0 = (rng.uniform(size=n) < 0.30 + 0.1 * v).astype(int)
    pd.DataFrame(
        {"y": np.where(d == 1, y1, y0), "d": d, "z": z, "zb": (z >= 2).astype(int)}
    ).to_csv(HERE / "ivmte_bounds_discrete.csv", index=False, lineterminator="\n")

    rng = np.random.default_rng(20261224)
    n = 1500
    z1 = rng.uniform(-2, 2, size=n)
    v = rng.uniform(size=n)
    d = (v < 1 / (1 + np.exp(-(0.1 + 0.9 * z1)))).astype(int)
    y1 = (rng.uniform(size=n) < 0.8 - 0.4 * v).astype(int)
    y0 = (rng.uniform(size=n) < 0.25 + 0.2 * v).astype(int)
    pd.DataFrame({"y": np.where(d == 1, y1, y0), "d": d, "z1": np.round(z1, 6)}).to_csv(
        HERE / "ivmte_bounds_continuous.csv", index=False, lineterminator="\n"
    )
