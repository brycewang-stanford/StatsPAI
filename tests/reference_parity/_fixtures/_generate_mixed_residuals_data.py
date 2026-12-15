"""Writes mixed_residuals_data.csv, the data of the residual-structure fits.

60 subjects at up to 7 integer times (about a fifth missing, so the lags have
gaps), an irregular real-valued time ``tm``, a subject-level binary ``g`` for
the ``by()`` versions, and the outcomes

* ``y``   random intercept + AR(2) errors (phi = 0.5, 0.25);
* ``yma`` random intercept + MA(2) errors (theta = 0.7, 0.3);
* ``yhet`` random intercept + independent errors with
  ``ln sd = -0.3 + 0.35 z + 0.5 g``.

Run: python _generate_mixed_residuals_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261214)
N, T = 60, 7
rows = []
for i in range(1, N + 1):
    g = i % 2
    u = rng.normal(0, 0.8)
    v = rng.normal(0, 0.8)
    sd = 1.0 + 0.6 * g
    w = rng.normal(0, 1, T + 50)
    e = np.zeros(T + 50)
    for k in range(2, T + 50):
        e[k] = 0.5 * e[k - 1] + 0.25 * e[k - 2] + w[k]
    a = rng.normal(0, 1, T + 2)
    m = a[2:] + 0.7 * a[1:-1] + 0.3 * a[:-2]
    tm = np.cumsum(rng.uniform(0.2, 1.8, T))
    for k in range(T):
        if rng.uniform() < 0.2:
            continue
        x = rng.normal()
        z = rng.normal()
        base = 1.0 + 0.5 * x + 0.1 * (k + 1)
        rows.append(
            dict(
                id=i,
                t=k + 1,
                tm=round(tm[k], 3),
                g=g,
                x=round(x, 4),
                z=round(z, 4),
                y=round(base + u + sd * e[50 + k], 5),
                yma=round(base + u + sd * m[k], 5),
                yhet=round(
                    base + v + np.exp(-0.3 + 0.35 * z + 0.5 * g) * rng.normal(), 5
                ),
            )
        )
pd.DataFrame(rows).to_csv(
    Path(__file__).with_name("mixed_residuals_data.csv"), index=False
)
