"""Rows that ``sp.hal_tmle(se_method='bootstrap', n_boot=20)`` draws from
``hal_tmle_data.csv`` with ``random_state=42``, one resample a line."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def make_resamples(n=200, draws=20):
    rng = np.random.default_rng(42)
    return np.vstack([rng.integers(0, n, n) for _ in range(draws)])


if __name__ == "__main__":
    pd.DataFrame(make_resamples()).to_csv(
        HERE / "hal_bootstrap_rows.csv", index=False, header=False
    )
