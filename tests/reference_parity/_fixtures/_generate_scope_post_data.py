"""Write the input of tests/reference_parity/test_scope_post_parity.py.

Run before ``_generate_scope_post_Stata.do`` and ``_generate_scope_post_R.R``.
Deterministic; the CSV is committed so every side reads identical bytes.

240 rows, 15 clusters nested in nothing else and a 30 x 8 panel: small enough
that t(N - K), t(G - 1) and z give visibly different p-values and limits.
Continuous covariates are positive, so elasticities are well defined.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261223)
units, periods = 30, 8
n = units * periods
uid = np.repeat(np.arange(1, units + 1), periods)
t = np.tile(np.arange(1, periods + 1), units)
cl = (uid - 1) // 2 + 1  # 15 clusters of two units
a = rng.normal(size=units)[uid - 1] * 0.6
c = rng.normal(size=15)[cl - 1] * 0.4
x1 = 2.0 + 0.6 * rng.normal(size=n) + 0.3 * a
x2 = np.exp(0.4 * rng.normal(size=n))
h = (rng.uniform(size=n) < 0.45).astype(int)
g = rng.choice([1, 2, 3], size=n, p=[0.4, 0.35, 0.25])
z1, z2 = rng.normal(size=(2, n))
v = rng.normal(size=n)
xe = 1.0 + 0.7 * z1 + 0.5 * z2 + 0.6 * v
gd = np.array([0.0, 0.4, -0.3])[g - 1]
idx = 0.35 * x1 - 0.3 * x2 + 0.25 * h * x1 + gd + c
yl = 4.0 + idx + a + rng.normal(size=n) * (0.5 + 0.3 * x2)
yiv = 5.0 + 0.5 * xe + idx + 0.8 * v + rng.normal(size=n)
yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-(idx - 0.6)))).astype(int)
yc = rng.poisson(np.exp(0.2 + 0.8 * idx) * rng.gamma(2.0, 0.5, size=n))
w = rng.uniform(0.4, 2.2, size=n)
fw = rng.integers(1, 4, size=n)
expo = rng.uniform(1.0, 3.0, size=n)
pd.DataFrame(
    dict(uid=uid, t=t, cl=cl, x1=x1, x2=x2, h=h, g=g, z1=z1, z2=z2, xe=xe)
    | dict(yl=yl, yiv=yiv, yb=yb, yc=yc, w=w, fw=fw, expo=expo)
).to_csv(Path(__file__).parent / "scope_post.csv", index=False, float_format="%.17g")
