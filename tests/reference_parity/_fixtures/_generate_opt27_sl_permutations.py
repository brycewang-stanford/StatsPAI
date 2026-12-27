"""The three row permutations that ``sp.sl_importance`` draws with seed 5 on
opt27_dml.csv, counted from 1, for _generate_opt27_sl.R.

    python _generate_opt27_sl_permutations.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main() -> None:
    n = len(pd.read_csv(HERE / "opt27_dml.csv"))
    rng = np.random.default_rng(5)
    table = pd.DataFrame({f"p{k}": rng.permutation(n) + 1 for k in range(3)})
    table.to_csv(HERE / "opt27_sl_permutations.csv", index=False)


if __name__ == "__main__":
    main()
