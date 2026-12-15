"""Designs of stata_lasso_{a,b,c}.csv (run before _generate_stata_lasso.do).

a: 120 x 15, b: 200 x 30 with three unpenalised regressors, c: 60 x 90.
Synthetic, heteroskedastic, AR(1) regressors on different scales; rounded to
five decimals so that both programs read the same numbers.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
rng = np.random.default_rng(20261214)


def design(name, n, p, r, k, q):
    e = rng.standard_normal((n, p))
    X = np.empty((n, p))
    X[:, 0] = e[:, 0]
    for j in range(1, p):
        X[:, j] = r * X[:, j - 1] + np.sqrt(1 - r * r) * e[:, j]
    X = X * np.exp(rng.normal(0, 0.5, p)) + rng.normal(0, 1, p)
    Z = rng.standard_normal((n, q)) + (X[:, :1] if q else 0)
    b = np.zeros(p)
    b[:: max(p // k, 1)][:k] = np.array([1, -0.8, 0.5, 0.3, -0.25])[:k]
    s = X / X.std(0)
    y = 1 + s @ b + (Z @ np.arange(1, q + 1) * 0.3 if q else 0)
    y = y + rng.standard_normal(n) * (0.5 + 0.5 * np.abs(s[:, 0] - s[:, 0].mean()))
    cols = ["y"] + [f"z{i + 1}" for i in range(q)] + [f"x{i + 1}" for i in range(p)]
    pd.DataFrame(np.c_[y, Z, X], columns=cols).round(5).to_csv(
        HERE / f"stata_lasso_{name}.csv", index=False
    )


design("a", 120, 15, 0.5, 4, 0)
design("b", 200, 30, 0.6, 5, 3)
design("c", 60, 90, 0.4, 4, 0)
