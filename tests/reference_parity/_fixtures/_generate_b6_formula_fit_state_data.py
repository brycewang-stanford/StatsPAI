"""Data for the stateful-formula prediction parity (poly / ns after the
estimation frame is gone).

An Auto-like sample: ``hp`` (horsepower), ``wt`` (weight), ``origin`` in
{1, 2, 3}, ``year`` and ``mpg``, values rounded so that R and pandas read
the same doubles from the CSV, and a 0/1 ``train`` split (two thirds).
``_generate_b6_formula_fit_state_R.R`` fits the R models on the training
rows and predicts the others.

    python tests/reference_parity/_fixtures/_generate_b6_formula_fit_state_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
N = 240


def main() -> None:
    rng = np.random.default_rng(20261209)
    hp = np.round(rng.gamma(9.0, 12.0, N) + 40.0)
    wt = np.round(1500.0 + 18.0 * hp + rng.normal(0.0, 300.0, N))
    origin = rng.integers(1, 4, N)
    year = rng.integers(70, 83, N)
    mpg = (
        60.0
        - 0.42 * hp
        + 0.0011 * hp**2
        - 0.002 * wt
        + 0.6 * (year - 76)
        + 1.2 * (origin - 1)
        + rng.normal(0.0, 3.0, N)
    )
    frame = pd.DataFrame(
        {
            "mpg": np.round(mpg, 1),
            "hp": hp,
            "wt": wt,
            "origin": origin,
            "year": year,
            "train": (rng.uniform(size=N) < 2 / 3).astype(int),
        }
    )
    frame.to_csv(HERE / "b6_formula_fit_state_data.csv", index=False)


if __name__ == "__main__":
    main()
