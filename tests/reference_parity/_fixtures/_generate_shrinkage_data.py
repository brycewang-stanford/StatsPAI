"""Write shrinkage.csv for tests/reference_parity/test_shrinkage_R_parity.py.

120 rows, eight predictors in different units (two pairs strongly
correlated, three with no effect), a linear outcome, and a fold column that
assigns 20 rows to each of six folds at random. Values are rounded to six
decimals. Run once: ``python _generate_shrinkage_data.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    rng = np.random.default_rng(20261220)
    n = 120
    z = rng.normal(size=(n, 8))
    z[:, 1] = 0.8 * z[:, 0] + 0.6 * z[:, 1]
    z[:, 4] = -0.7 * z[:, 3] + 0.7 * z[:, 4]
    scale = np.array([1.0, 2.5, 0.2, 10.0, 1.0, 4.0, 0.5, 1.0])
    x = z * scale + np.array([0, 3, -1, 50, 0, 0, 2, 0])
    beta = np.array([1.0, -0.6, 0.0, 0.08, 0.5, 0.0, 0.0, 0.3])
    y = 2.0 + x @ beta + 1.5 * rng.normal(size=n)
    df = pd.DataFrame(x, columns=[f"x{j}" for j in range(1, 9)]).round(6)
    df.insert(0, "y", np.round(y, 6))
    df["fold"] = rng.permutation(np.repeat(np.arange(1, 7), n // 6))
    df.to_csv(HERE / "shrinkage.csv", index=False, lineterminator="\n")
