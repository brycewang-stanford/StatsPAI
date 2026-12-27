"""Data of the 2026-12-27 comparison of limited dependent variable models.

Made to be awkward: clusters with ids that are neither consecutive nor
equally large, missing values in every kind of column, weights with zeros,
a collinear regressor (x3), a factor with a rare level, categories that are
not 0, 1, 2 and an unbalanced panel.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261227)
n = 640
ids = np.array([3, 7, 8, 21, 40, 41, 55, 90, 107, 300])
size = np.array([12, 9, 7, 6, 5, 5, 4, 3, 2, 2], float)
firm = np.sort(rng.choice(ids, n, p=size / size.sum()))
u = dict(zip(ids, rng.normal(0, 0.25, len(ids))))
u = np.array([u[v] for v in firm])
d = pd.DataFrame({"firm": firm})
d["pid"] = 1000 + 7 * np.sort(rng.integers(0, 110, n))
d["wave"] = d.groupby("pid").cumcount() + 1
d.loc[d.index % 5 == 0, "wave"] += 10
d["x1"] = rng.normal(size=n).round(4)
d["x2"] = (0.5 * d["x1"] + rng.normal(size=n) > 0).astype(int)
d["x3"] = (2 * d["x1"] - d["x2"]).round(4)
d["z"] = rng.normal(size=n).round(4)
d["f"] = rng.choice([2, 5, 9], n, p=[0.55, 0.38, 0.07])
d["off"] = rng.normal(0, 0.3, n).round(3)
d["expo"] = (rng.gamma(4, 0.5, n) + 0.1).round(3)
d["fw"] = rng.integers(1, 5, n)
d["pw"] = (rng.gamma(2, 1, n) + 0.05).round(3)
x1, x2, z = d["x1"], d["x2"], d["z"]
shift = 0.3 * (d["f"] == 5) - 0.4 * (d["f"] == 9)
d["f5"], d["f9"] = (d["f"] == 5).astype(int), (d["f"] == 9).astype(int)
eta = 0.6 + 0.35 * x1 - 0.4 * x2 + shift + u
mu = np.exp(eta + np.log(d["expo"]) + d["off"])
alpha = np.exp(-0.6 + 0.5 * z)
d["yn"] = rng.poisson(mu * rng.gamma(1 / alpha, alpha))
d["yp"] = rng.poisson(np.exp(eta) * rng.gamma(6, 1 / 6, n))
zero = rng.random(n) < 1 / (1 + np.exp(0.8 - 0.9 * z))
d["yz"] = np.where(zero, 0, d["yp"])
common = rng.poisson(np.exp(-0.6 + 0.2 * x1))
d["b1"] = rng.poisson(np.exp(0.1 + 0.3 * x1 + u)) + common
d["b2"] = rng.poisson(np.exp(0.4 - 0.3 * x2 + 0.2 * z)) + common
R = np.array([[1, 0.5, 0.3], [0.5, 1, 0.4], [0.3, 0.4, 1]])
e = rng.multivariate_normal(np.zeros(3), R, n, method="cholesky")
lin = 0.2 + 0.5 * x1 - 0.5 * x2 + shift + u
d["bin"] = (lin + e[:, 0] > 0).astype(int)
d["bin2"] = (0.1 + 0.6 * z - 0.3 * x1 + e[:, 1] > 0).astype(int)
d["bin3"] = (-0.3 + 0.4 * x2 + 0.4 * z + e[:, 2] > 0).astype(int)
star = 1.5 * lin + rng.logistic(size=n)
d["ord"] = np.select([star < -1.5, star < 0.6, star < 3.6], [1, 2, 5], 7)
g = np.column_stack([np.zeros(n), 0.2 + 0.7 * x1 - 0.3 * x2, -0.4 - 0.2 * x1 + 0.6 * z])
d["cat"] = np.array([10, 20, 40])[(g + rng.gumbel(size=(n, 3))).argmax(1)]
d["yc"] = (1 + lin + 0.8 * e[:, 0]).round(6)
d["ysel"] = d["yc"].where(d["bin2"] == 1)
d["osel"] = d["bin"].where(d["bin2"] == 1)
d["cost"] = np.exp(1 + 0.5 * lin) * rng.gamma(1.5, 1 / 1.5, n)
d["cost"] = d["cost"].round(6)
d["w"] = (0.4 * x1 + 0.7 * z + 0.6 * e[:, 0] + rng.normal(size=n)).round(4)
d["u01"] = (0.02 + 0.96 / (1 + np.exp(-0.5 * lin - e[:, 2]))).round(5)
# gaps, at different rows
for k, c in enumerate(["x1", "z", "off", "expo", "fw", "pw", "yn", "yp", "yz", "cat"]):
    d.loc[rng.choice(n, 4 + k % 3, replace=False), c] = np.nan
d["fir2"] = d["firm"].astype(float)
d.loc[rng.choice(n, 5, replace=False), "fir2"] = np.nan
d.loc[rng.choice(np.flatnonzero(d["pw"].notna()), 6, replace=False), "pw"] = 0.0
d["x3"] = (2 * d["x1"] - d["x2"]).round(4)
# whole clusters of weight zero
d["pz"] = d["pw"].where(~d["firm"].isin([107, 300]) | d["pw"].isna(), 0.0)
d = d.sample(frac=1, random_state=5).reset_index(drop=True)
d["row"] = np.arange(1, n + 1)
d.to_csv(Path(__file__).with_name("opt27_limdep_data.csv"), index=False)
