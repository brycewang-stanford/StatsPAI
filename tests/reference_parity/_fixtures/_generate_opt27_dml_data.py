"""Data and folds of the ``opt27_dml`` comparison (synthetic, 360 rows).

``kf0..2`` are the folds that ``dml_model_averaging(seed=0, n_rep=3)`` draws and
``sk0..2`` those of ``dml_did(random_state=42, n_rep=3)``, so that R can use them.
``opt27_dml_panel.csv`` is an unbalanced weighted panel of 45 units and 8 periods.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

rng = np.random.default_rng(31)
n = 360
x = rng.normal(size=(n, 3)).round(3)
x[:, 2] = (0.6 * x[:, 0] + x[:, 2]).round(3)
cl = rng.choice(np.r_[2, 5, 11:60:3, 100, 104], n)
shock = pd.Series(rng.normal(size=200))[cl].to_numpy()
d = pd.DataFrame(x, columns=["x1", "x2", "x3"])
d["z"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.4 * d.x1))) * 1
index = 0.7 * d.x1 - 0.5 * d.x2 + 0.3 * shock
d["db"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-index - d.z + 0.5))) * 1
d["d"] = (0.5 * d.x1 + 0.3 * d.x3 + 0.8 * d.z + rng.normal(size=n)).round(4)
error = 0.5 * shock + rng.normal(size=n)
d["y"] = (0.7 * d.d + d.x1 + 0.4 * d.x2**2 + error).round(4)
d["yb"] = (0.7 * d.db + d.x1 + 0.4 * d.x2**2 + error).round(4)
d["wt"] = np.exp(0.6 * rng.normal(size=n)).round(3)
d["cl"] = cl
codes = pd.factorize(cl)[0]
d["fold"] = rng.permutation(n) % 4
d["cfold"] = (rng.permutation(codes.max() + 1) % 4)[codes]
for r in range(3):
    plain = KFold(4, shuffle=True, random_state=r).split(x)
    strat = StratifiedKFold(4, shuffle=True, random_state=42 + r).split(x, d["db"])
    for name, splits in (("kf", plain), ("sk", strat)):
        for k, (_, test) in enumerate(splits):
            d.loc[test, f"{name}{r}"] = k
rare = np.random.default_rng(32).uniform(size=n) < 1 / (1 + np.exp(3 - d.x1))
d["rare"] = rare * 1
for name in ("db", "rare"):  # the folds of a cross-validated classifier
    for k, (_, test) in enumerate(StratifiedKFold(5).split(x, d[name])):
        d.loc[test, f"cv_{name}"] = k
d.to_csv(Path(__file__).parent / "opt27_dml.csv", index=False, float_format="%.17g")

unit = np.repeat(np.arange(45), 8)
time = np.tile(np.arange(2001, 2009), 45)
a = rng.normal(size=45)[unit] + 0.1 * (time - 2004)
p = pd.DataFrame({"id": 3 * unit + 7, "t": time, "fold": rng.permutation(45)[unit] % 4})
p["x1"] = (0.5 * a + rng.normal(size=360)).round(4)
p["x2"] = rng.normal(size=360).round(4)
p["d"] = (0.6 * p.x1 + a + rng.normal(size=360)).round(4)
p["db"] = (p.d > 0) * 1
p["y"] = (0.5 * p.d + p.x1 - p.x2 + 2 * a + rng.normal(size=360)).round(4)
p["wt"] = np.exp(0.7 * rng.normal(size=360)).round(3)
p = p[rng.uniform(size=360) < 0.8]
p.to_csv(
    Path(__file__).parent / "opt27_dml_panel.csv", index=False, float_format="%.17g"
)
