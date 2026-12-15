"""Write costs.csv, the data of the cost-regression parity fixtures.

Run from the repository root. ``cost`` has a Box-Cox link (lambda 0.5) and
variance 0.6 mu^1.6; ``spend`` is generalized gamma with a scale that varies
with ``x1``; ``visits`` is a count with a quadratic variance.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261214)
n = 1000
x1 = np.round(rng.normal(size=n), 4)
x2 = (rng.random(n) < 0.45).astype(int)
grp = np.repeat(np.arange(1, 51), n // 50)
w = np.round(rng.uniform(0.5, 2.0, n), 3)
lam = 0.5
mu = (1 + lam * (0.3 + 0.25 * x1 + 0.5 * x2)) ** (1 / lam)
v = 0.6 * mu**1.6
cost = rng.gamma(mu**2 / v, v / mu)
kappa, sigma = 0.6, np.exp(-0.3 + 0.2 * x1)
g = rng.gamma(kappa**-2, size=n)
spend = np.exp(1.0 + 0.4 * x1 + 0.3 * x2 + sigma / kappa * np.log(kappa**2 * g))
m = np.exp(0.5 + 0.3 * x1 + 0.4 * x2)
visits = rng.poisson(m * rng.gamma(2.0, 0.5, n))
out = pd.DataFrame(
    {
        "grp": grp,
        "x1": x1,
        "x2": x2,
        "w": w,
        "cost": np.round(cost, 6),
        "spend": np.round(spend, 6),
        "visits": visits,
    }
)
out.to_csv(Path(__file__).with_name("costs.csv"), index=False)
