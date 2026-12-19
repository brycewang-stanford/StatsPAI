"""Data for the ``sp.bayes_principal_strat`` screen against R ``PStrata``.

A randomised experiment with two-sided non-compliance: 1200 units, about
47% compliers, 28% never-takers and 25% always-takers, a normal outcome
with a complier effect of 2 and stratum-specific means.

    python tests/reference_parity/_fixtures/_generate_bayes_principal_strat_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "bayes_principal_strat_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 1200
    g = rng.choice(3, size=n, p=[0.47, 0.28, 0.25])  # complier, never, always
    z = rng.permutation(np.arange(n) % 2)
    w = np.where(g == 2, 1, np.where(g == 1, 0, z))
    mean = np.array([1.0, 0.4, 1.8])[g] + 2.0 * w * (g == 0)
    y = mean + rng.normal(size=n)
    pd.DataFrame({"y": y, "z": z, "w": w}).to_csv(
        OUT, index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
