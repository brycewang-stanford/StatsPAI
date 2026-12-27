"""Resampled rows and units of the bootstraps in test_opt27_qte_R_parity.py.

They are the draws the functions make with seed 5, written out (one column per
replication, counted from 1) so that R can use the same ones.

    python _generate_opt27_qte_rows.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SEED, B = 5, 8


def main() -> None:
    n = len(pd.read_csv(HERE / "dq_iv.csv"))
    units = pd.read_csv(HERE / "qte_panel_hd.csv")["unit"].nunique()
    legacy, new = np.random.RandomState(SEED), np.random.default_rng(SEED)
    clusters = np.random.default_rng(SEED)
    draws = {
        "rows": [legacy.choice(n, n, replace=True) for _ in range(B)],
        "rows_iv": [new.integers(0, n, size=n) for _ in range(B)],
        "units": [clusters.integers(0, units, size=units) for _ in range(B)],
    }
    for name, columns in draws.items():
        table = pd.DataFrame({f"b{k}": c + 1 for k, c in enumerate(columns)})
        table.to_csv(HERE / f"opt27_qte_{name}.csv", index=False)


if __name__ == "__main__":
    main()
