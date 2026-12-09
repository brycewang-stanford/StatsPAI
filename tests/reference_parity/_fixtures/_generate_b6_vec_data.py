"""Synthetic cointegrated system for tests/test_b6_vec_lm_svar_bvar.py.

Three I(1) series with two cointegrating relations (y1 - 0.9 y3 and
y2 - 1.2 y3), adjustment of y1 to the first only, of y2 to the second only,
and one lag of short-run dynamics. Run from the repository root:

    python tests/reference_parity/_fixtures/_generate_b6_vec_data.py

Writes tests/reference_parity/_fixtures/b6_vec_coint3.csv; the Stata 18
numbers are produced by _generate_b6_vec_Stata.do on that file.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261209)
n = 120
alpha = np.array([[-0.25, 0.0], [0.0, -0.35], [0.06, -0.24]])
beta = np.array([[1.0, 0.0], [0.0, 1.0], [-0.9, -1.2]])
gamma = np.array([[0.1, -0.2, 0.3], [-0.1, 0.1, 0.0], [-0.2, 0.0, 0.1]])
chol = np.linalg.cholesky(np.array([[4.0, 0.8, 0.6], [0.8, 2.0, 1.4], [0.6, 1.4, 2.2]]))
y = np.zeros((n, 3))
y[0] = [90.0, 120.0, 100.0]
y[1] = y[0] + chol @ rng.standard_normal(3)
for t in range(2, n):
    dy = alpha @ (beta.T @ y[t - 1]) + gamma @ (y[t - 1] - y[t - 2])
    y[t] = y[t - 1] + dy + chol @ rng.standard_normal(3)
out = pd.DataFrame(y, columns=["y1", "y2", "y3"])
out.insert(0, "t", np.arange(1, n + 1))
path = Path(__file__).with_name("b6_vec_coint3.csv")
out.to_csv(path, index=False, float_format="%.17g")
