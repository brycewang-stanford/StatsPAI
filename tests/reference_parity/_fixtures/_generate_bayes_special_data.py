"""Data of the Stata comparison of sp.bayes_mvn, sp.bayes_heckman and
sp.bayes_recurrent (``_generate_bayes_special_stata.do``)."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(220)

# three occasions, covariate per subject
S = np.array([[1.0, 0.7, 0.4], [0.7, 1.5, 0.9], [0.4, 0.9, 2.0]])
n = 60
x = rng.normal(size=n).round(4)
e = rng.multivariate_normal(np.zeros(3), S, size=n)
Y = (2 + 0.6 * np.arange(3) + 0.5 * x[:, None] + e).round(4)
pd.DataFrame(
    {"id": range(n), "x": x, "y1": Y[:, 0], "y2": Y[:, 1], "y3": Y[:, 2]}
).to_csv(HERE / "bayes_mvn_data.csv", index=False)

# selection model
n = 400
x, z = rng.normal(size=(2, n)).round(4)
e = rng.multivariate_normal([0, 0], [[1.44, 0.72], [0.72, 1.0]], size=n)
s = (0.3 + 0.4 * x + 0.8 * z + e[:, 1] > 0).astype(int)
y = np.where(s == 1, (1 + 0.8 * x + e[:, 0]).round(4), np.nan)
pd.DataFrame({"y": y, "x": x, "z": z, "s": s}).to_csv(
    HERE / "bayes_heckman_data.csv", index=False
)

# recurrent events: Weibull gaps with shape 1.4, log frailty sd 0.6
rows = []
for i in range(60):
    xi, u = i % 2, rng.normal(0, 0.6)
    t, end = 0.0, rng.uniform(1.0, 4.0)
    while True:
        gap = rng.weibull(1.4) * np.exp(-(0.1 + 0.7 * xi + u) / 1.4)
        stop = round(min(t + gap, end), 4)
        if stop <= t:
            break
        rows.append((i, xi, round(t, 4), stop, int(t + gap < end)))
        t = stop
        if stop >= round(end, 4):
            break
pd.DataFrame(rows, columns=["id", "x", "start", "stop", "event"]).to_csv(
    HERE / "bayes_recurrent_data.csv", index=False
)
