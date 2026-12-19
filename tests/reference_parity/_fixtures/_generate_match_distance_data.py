"""Data for the ``sp.match_distance`` fixture (R ``DOS2`` and ``iTOS``).

60 units, 18 treated: a continuous covariate ``x1``, a covariate with ties
``x2``, a three-level nominal covariate ``f``, a propensity-like score ``p``
rounded to three decimals (so that caliper comparisons do not sit on a
rounding boundary) and an integer score ``iscore``.

    python tests/reference_parity/_fixtures/_generate_match_distance_data.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).parent / "match_distance_data.csv"


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 60
    x1 = rng.normal(size=n)
    x2 = rng.integers(0, 6, n).astype(float)
    f = rng.integers(1, 4, n)
    lin = 0.8 * x1 + 0.3 * (x2 - 2.5) - 0.9
    z = rng.binomial(1, 1 / (1 + np.exp(-lin)), n)
    p = np.round(1 / (1 + np.exp(-lin + rng.normal(scale=0.3, size=n))), 3)
    iscore = rng.integers(0, 5, n)
    pd.DataFrame({"z": z, "x1": x1, "x2": x2, "f": f, "p": p, "iscore": iscore}).to_csv(
        OUT, index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
