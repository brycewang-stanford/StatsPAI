"""Data for tests/reference_parity/test_regdiag_parity.py.

A time-ordered regression with AR(1), heteroskedastic errors: 150 rows,
values rounded to four decimals so that every CSV parser reads the same
doubles. Written once; R, Stata and the test read the same bytes.

Run from the repository root:
    python tests/reference_parity/_fixtures/_generate_regdiag_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(20261220)
    n = 150
    x1 = rng.uniform(1.0, 9.0, size=n)
    x2 = rng.normal(size=n)
    d = (rng.uniform(size=n) < 0.4).astype(int)
    u = rng.normal(size=n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.35 * e[t - 1] + u[t]
    y = 1.0 + 0.8 * x1 - 0.5 * x2 + 0.6 * d + 0.05 * x1**2 + (0.4 + 0.25 * x1) * e
    out = pd.DataFrame(
        {
            "t": np.arange(1, n + 1),
            "y": np.round(y, 4),
            "x1": np.round(x1, 4),
            "x2": np.round(x2, 4),
            "d": d,
        }
    )
    here = Path(__file__).parent
    out.to_csv(here / "regdiag_data.csv", index=False)


if __name__ == "__main__":
    main()
