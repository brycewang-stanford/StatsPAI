"""Data of test_i3sls_parity.py: three simultaneous equations, 160 rows.

Equations of different length, errors correlated across equations and of
different scale, ties in ``x2`` and ``w1``, and missing values in an outcome, a
regressor and an instrument. Fixed file, drawn once:
    python _generate_i3sls_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261229)
n = 160
x1, w2, w3 = rng.normal(size=(3, n))
x2 = rng.integers(0, 4, n).astype(float)
w1 = np.round(rng.normal(size=n), 1)
L = np.array([[1.0, 0, 0], [0.7, 0.8, 0], [-0.5, 0.4, 0.6]])
e = rng.standard_t(6, size=(n, 3)) @ L.T * [1.0, 1.5, 0.2]
# y1 = .5 y2 + x1 + x2 + e1, y2 = -.6 y1 + 2 y3 + x2 + w1 + e2,
# y3 = .1 y1 + x1 + w2 + w3 + e3
B = np.array([[1, -0.5, 0], [0.6, 1, -2.0], [-0.1, 0, 1]])
rhs = np.column_stack(
    [1 + x1 + 0.4 * x2, 2 - x2 + 1.5 * w1, 1.5 * w2 - 1.0 * w3 + 0.1 * x1]
)
y = np.linalg.solve(B, (rhs + e).T).T
df = pd.DataFrame(
    {"y1": y[:, 0], "y2": y[:, 1], "y3": y[:, 2], "x1": x1, "x2": x2, "w1": w1}
).assign(w2=w2, w3=w3)
df.loc[[7, 90], "y2"] = np.nan
df.loc[31, "x1"] = np.nan
df.loc[[60, 61], "w3"] = np.nan
df.round(8).to_csv(Path(__file__).parent / "i3sls_data.csv", index=False)
