"""Write diagnose.csv for tests/reference_parity/test_diagnose_parity.py.

250 rows: three correlated regressors (x2 is close to a linear function of
x1, so its variance inflation is far from 1), an outcome with a quadratic
term left out of the model and a variance that grows with x1. Six cells are
empty (two in y, four in regressors) so that the estimation sample is not
the file. Values are rounded to six decimals. Run once:
``python _generate_diagnose_data.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    rng = np.random.default_rng(20261220)
    n = 250
    x1 = rng.normal(size=n)
    x2 = 0.9 * x1 + 0.3 * rng.normal(size=n)
    x3 = rng.uniform(0, 4, size=n) + 0.4 * x1
    e = rng.normal(size=n) * np.exp(0.4 * x1)
    y = 1.0 + 0.8 * x1 - 0.5 * x2 + 0.6 * x3 + 0.25 * x3**2 + e
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3}).round(6)
    df.loc[[7, 120], "y"] = np.nan
    df.loc[[33], "x1"] = np.nan
    df.loc[[60, 201], "x2"] = np.nan
    df.loc[[149], "x3"] = np.nan
    df.to_csv(HERE / "diagnose.csv", index=False, lineterminator="\n")
