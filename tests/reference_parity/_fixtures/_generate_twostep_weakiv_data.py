"""Data of the ``sp.twostep_weakiv`` fixture: two endogenous regressors, four
instruments, heteroskedastic errors, 50 clusters. Run from this folder before
``_generate_twostep_weakiv_Stata.do``."""

import numpy as np
import pandas as pd

rng = np.random.default_rng(12)
n = 300
z = rng.normal(size=(n, 4))
w = rng.normal(size=n)
u = rng.normal(size=n)
x1 = z @ [0.18, 0.12, 0.1, 0] + 0.5 * w + 0.6 * u + rng.normal(size=n)
x2 = z @ [0, 0.3, 0.0, 0.4] + 0.3 * w - 0.4 * u + rng.normal(size=n)
y = 0.5 * x1 - 0.3 * x2 + 0.4 * w + u * (1 + 0.3 * abs(z[:, 0]))
y = y + rng.normal(size=n) * 0.5
columns = ["y", "x1", "x2", "w", "z1", "z2", "z3", "z4", "cl"]
pd.DataFrame(np.c_[y, x1, x2, w, z, np.arange(n) // 6], columns=columns).round(
    6
).to_csv("twostep_weakiv.csv", index=False)
