"""Data of ``test_stahel_donoho_equals_robmv_with_repeated_rows``.

Every row is repeated, twice with two variables (42 rows) and four times with
three (44 rows). The order statistics that Stata ``robmv sd`` averages in its
modified MAD are then tied with those of the median, so its outlyingness is
the one with the plain MAD. The first rows are outliers.

    python tests/reference_parity/_fixtures/_generate_opt27_sde_ties_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    rng = np.random.default_rng(31)
    for p, distinct, times in ((2, 21, 2), (3, 11, 4)):
        L = np.tril(rng.uniform(0.3, 1.2, size=(p, p)))
        x = rng.normal(size=(distinct, p)) @ L.T
        x[: distinct // 6] += 7
        frame = pd.DataFrame(x, columns=[f"x{j + 1}" for j in range(p)]).round(5)
        frame.loc[frame.index.repeat(times)].to_csv(
            Path(__file__).parent / f"opt27_sde_ties_{p}.csv",
            index=False,
            lineterminator="\n",
        )
