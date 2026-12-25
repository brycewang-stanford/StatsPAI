"""Write the simulated panel of test_synth_global_v_parity.py.

Run before ``_generate_synth_global_v_R.R``. One treated unit (``unit == 1``)
and eleven donors, 16 periods, treatment from period 13. The outcome follows
two factors; ``x1`` to ``x4`` are noisy functions of the loadings in different
units, so the predictors conflict and the loss has several local minima. A few
cells of ``x3`` are missing: the predictor is the mean of the others.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "_fixtures"


def main() -> None:
    rng = np.random.default_rng(20261225)
    n, periods = 12, 16
    load = rng.uniform(0.0, 1.0, size=(n, 3))
    load[0] = 0.5 * load[1] + 0.3 * load[2] + 0.2 * load[3] + [0.05, -0.04, 0.1]
    factor = np.cumsum(rng.normal(0.5, 1.0, size=(periods, 3)), axis=0)
    y = 50 + 6 * load @ factor.T + rng.normal(scale=0.8, size=(n, periods))
    y[0, 12:] -= 5.0
    base = np.column_stack(
        [
            1000 * (load[:, 0] + 0.15 * rng.normal(size=n)),
            load[:, 1] + 0.15 * rng.normal(size=n),
            0.01 * (load[:, 2] + 0.2 * rng.normal(size=n)),
            20 * (load.sum(axis=1) + 0.3 * rng.normal(size=n)),
        ]
    )
    rows = []
    for i in range(n):
        for t in range(periods):
            x = base[i] * (1 + 0.02 * rng.normal(size=4))
            rows.append([i + 1, t + 1, y[i, t], *x])
    df = pd.DataFrame(rows, columns=["unit", "time", "y", "x1", "x2", "x3", "x4"])
    gone = (df["unit"] % 4 == 1) & df["time"].isin([2, 7])
    df.loc[gone, "x3"] = np.nan
    df.round(6).to_csv(OUT / "synth_global_v.csv", index=False)


if __name__ == "__main__":
    main()
