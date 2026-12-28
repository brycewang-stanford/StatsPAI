"""A second data set for the time-series options (review of 2026-12-28): 170
periods, a threshold series rounded to one decimal, a series with gaps
(``bm``), three trending levels of which two are cointegrated, and counts with
an exposure. Run: python <this file>
"""

from pathlib import Path

import numpy as np
import pandas as pd

r = np.random.default_rng(99)
n = 170
e = r.normal(size=(n, 6))
y = np.zeros((n, 3))
z = np.zeros(n)
A = np.array([[0.4, 0.2, 0], [0.1, 0.5, -0.2], [0, 0.1, 0.3]])
for t in range(1, n):
    y[t] = 0.3 + A @ y[t - 1] + e[t, :3]
    z[t] = 0.5 * z[t - 1] + e[t, 3]
x = np.cumsum(e[:, :3] + [0.1, 0, 0], 0)
x[:, 1] = x[:, 0] * 0.8 + y[:, 1]
off = np.log(np.linspace(1, 3, n))
d = pd.DataFrame(
    dict(a=y[:, 0], b=y[:, 1], c=y[:, 2], z=np.round(z, 1), x1=e[:, 4], x2=e[:, 5])
)
d = d.assign(l1=x[:, 0], l2=x[:, 1], l3=x[:, 2], off=off)
d["cnt"] = r.poisson(np.exp(0.4 + 0.3 * e[:, 4] + off))
d["bm"] = d["b"].where(~d.index.isin([20, 21, 77]))
d.round(8).to_csv(Path(__file__).with_name("opt27_ts_review_data.csv"), index=False)
