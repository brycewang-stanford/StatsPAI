"""Simulated data for ``_generate_mismeasured_Stata.do``:
``mismeasured.csv``.

``x`` is the true regressor (kept for reference), ``w1 w2 w3`` are measurements
with classical error, ``w3`` missing for a third of the rows. Run from the
repository root:
python tests/reference_parity/_fixtures/_generate_mismeasured_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "mismeasured.csv"


def main() -> None:
    rng = np.random.default_rng(13)
    n = 600
    z = rng.normal(size=n)
    x = 0.2 + 0.3 * z + 0.6 * rng.normal(size=n)
    w = x[:, None] + 0.4 * rng.normal(size=(n, 3))
    w[rng.random(n) < 1 / 3, 2] = np.nan
    eta = -0.2 + 0.8 * x + 0.3 * z
    df = pd.DataFrame(
        {
            "g": np.arange(n) // 12,
            "x": x,
            "z": z,
            "w1": w[:, 0],
            "w2": w[:, 1],
            "w3": w[:, 2],
            "v": 0.7 * x + 0.5 * rng.normal(size=n),
            "count": rng.poisson(np.exp(eta)),
            "bin": (eta + rng.logistic(size=n) > 0).astype(int),
            "lin": eta + 0.7 * rng.normal(size=n),
            "pos": np.exp(eta) * rng.gamma(3.0, 1 / 3, size=n) + 0.001,
        }
    ).round(5)
    df.to_csv(OUT, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
