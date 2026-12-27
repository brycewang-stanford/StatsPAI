"""Write the data sets. Usage: python -I make_data.py DATADIR

castle.csv        50 states x 11 years, bundled with StatsPAI (real data)
jobs.csv          simulated worker-firm-year panel, about 7,200 rows, no singletons
jobs_single.csv   jobs.csv plus 120 workers observed once (singletons)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statspai as sp

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

df = sp.load_dataset("castle_doctrine")
df["region"] = df["northeast"] + 2 * df["midwest"] + 3 * df["south"] + 4 * df["west"]
df[["sid", "year", "region", "l_homicide", "homicide", "post", "popwt"]].to_csv(
    out / "castle.csv", index=False
)

rng = np.random.default_rng(20261227)
W, F, T, IND = 1000, 100, 8, 10


def outcomes(d, a, psi, lam):
    n = len(d)
    w, f, t = d["worker"].to_numpy(), d["firm"].to_numpy(), d["year"].to_numpy()
    u = rng.normal(size=n) + 0.5 * rng.normal(size=F)[f]
    d["x1"] = 0.5 * a[w] + 0.3 * psi[f] + rng.normal(size=n)
    d["x2"] = 0.2 * lam[t] + rng.normal(size=n)
    d["z"] = rng.normal(size=n) + 0.3 * psi[f]
    d["d"] = 0.7 * d["z"] + 0.3 * d["x1"] + 0.6 * u + rng.normal(size=n)
    fe = a[w] + psi[f] + lam[t]
    d["y"] = 0.8 * d["x1"] - 0.4 * d["x2"] + 0.5 * d["d"] + fe + u
    d["count"] = rng.poisson(np.exp(-0.3 + 0.25 * d["x1"] - 0.1 * d["x2"] + 0.4 * fe))
    d["w"] = rng.uniform(0.5, 3.0, size=n)
    return d


def panel():
    firm = rng.integers(0, F, size=W)
    rows = []
    for t in range(T):
        move = rng.uniform(size=W) < 0.25
        firm = np.where(move, rng.integers(0, F, size=W), firm)
        seen = rng.uniform(size=W) < 0.9
        rows.append(pd.DataFrame({"worker": np.arange(W), "firm": firm, "year": t})[seen])
    d = pd.concat(rows, ignore_index=True)
    return d[d.groupby("worker")["year"].transform("size") > 1]


main = panel()
extra = pd.DataFrame(
    {"worker": np.arange(W, W + 120), "firm": rng.integers(0, F, 120), "year": rng.integers(0, T, 120)}
)
alld = pd.concat([main, extra], ignore_index=True)
a, psi, lam = rng.normal(size=W + 120), 0.5 * rng.normal(size=F), 0.2 * np.arange(T)
alld = outcomes(alld, a, psi, lam)
alld["industry"] = alld["firm"] % IND
alld["indyear"] = alld["industry"] * 100 + alld["year"]
alld[alld["worker"] < W].to_csv(out / "jobs.csv", index=False)
alld.to_csv(out / "jobs_single.csv", index=False)
for n in ("castle", "jobs", "jobs_single"):
    d = pd.read_csv(out / f"{n}.csv")
    print(n, d.shape, "missing", int(d.isna().sum().sum()))
