"""Download the two public files with DoubleML's own loaders, simulate two more, fix the folds, export to CSV."""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
from doubleml.datasets import fetch_401K, fetch_bonus
from sklearn.model_selection import KFold, StratifiedKFold

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)

def folds(strata, seed=1, k=5):
    f = np.empty(len(strata), int)
    for i, (_, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(strata)), strata)):
        f[te] = i
    return f

# 401(k): 9,915 households, SIPP 1991. The nine controls are DoubleML's x_cols.
x = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
p = fetch_401K(return_type="DataFrame")[["net_tfa", "e401", "p401"] + x].astype(float)
p["fold"] = folds(p.e401)
p["fold_zd"] = folds(p.e401.astype(int).astype(str) + "_" + p.p401.astype(int).astype(str))   # the split Causalis' IIVM draws
p.to_csv(out / "pension.csv", index=False, float_format="%.17g")

# Pennsylvania reemployment bonus experiment, 5,099 claims. Outcome is the log of unemployment weeks.
o = fetch_bonus(return_type="DoubleMLData")
b = pd.DataFrame(np.column_stack([o.y, o.d, o.x]), columns=["y", "d"] + [c.replace("[", "_").replace("]", "") for c in o.x_cols])
b["fold"] = folds(b.d)
b.to_csv(out / "bonus.csv", index=False, float_format="%.17g")

# Simulated, effect of d is 1 for everybody. The page builds the same data in its first code block.
rng = np.random.default_rng(2027); n = 2000
X = rng.normal(size=(n, 5))
d = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.5 * X[:, 1])))).astype(int)
y = 1.0 * d + X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(size=n)
s = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, 6)]).assign(d=d, y=y, fold=np.arange(n) % 5)
s.to_csv(out / "sim.csv", index=False, float_format="%.17g")

# Simulated, 80 clusters of 25, two continuous treatments with effects 0.5 and -0.25.
rng = np.random.default_rng(2028); G, m = 80, 25; g = np.repeat(np.arange(G), m); n = G * m
X = rng.normal(size=(n, 5)); a, v = rng.normal(size=(2, G)) * 0.7
d1 = 0.8 * X[:, 0] + v[g] + rng.normal(size=n); d2 = 0.5 * X[:, 1] + 0.3 * d1 + rng.normal(size=n)
y = 0.5 * d1 - 0.25 * d2 + X[:, 0] + 0.5 * X[:, 2] + a[g] + rng.normal(size=n)
c = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, 6)]).assign(d1=d1, d2=d2, y=y, g=g, fold=(g * 7 + 3) % 5)
c.to_csv(out / "cluster.csv", index=False, float_format="%.17g")

# Simulated two-period panel in wide form, ATT = 2, trends that depend on x.
rng = np.random.default_rng(2029); n = 2000
X = rng.normal(size=(n, 4)); d = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.6 * X[:, 0] - 0.4 * X[:, 1])))).astype(int)
u = rng.normal(size=n) + X[:, 0]
y0 = u + rng.normal(size=n); y1 = u + 1 + X[:, 0] + 0.5 * X[:, 1] + 2 * d + rng.normal(size=n)
t = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, 5)]).assign(d=d, y0=y0, y1=y1, dy=y1 - y0, fold=folds(d))
t.to_csv(out / "did.csv", index=False, float_format="%.17g")

for f in sorted(out.glob("*.csv")):
    k = pd.read_csv(f)
    print(f.name, k.shape, "sha256", hashlib.sha256(f.read_bytes()).hexdigest())
