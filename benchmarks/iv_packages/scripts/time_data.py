"""Simulated file for the large-sample timing only (no estimate from it is quoted). Usage: time_data.py DATA_DIR"""
import sys
import numpy as np, pandas as pd
rng = np.random.default_rng(20261227)
n = 500_000
f1, f2 = rng.integers(0, 10_000, n), rng.integers(0, 50, n)
z, x = rng.normal(size=(n, 2)), rng.normal(size=(n, 5))
a1, a2, u = rng.normal(size=10_000), rng.normal(size=50), rng.normal(size=n)
d = z @ [0.3, 0.2] + x @ np.full(5, 0.1) + a1[f1] + a2[f2] + u + rng.normal(size=n)
y = 0.5 * d + x @ np.full(5, 0.2) + a1[f1] - a2[f2] + u + rng.normal(size=n)
pd.DataFrame({"y": y, "d": d, "z1": z[:, 0], "z2": z[:, 1], **{f"x{i+1}": x[:, i] for i in range(5)}, "f1": f1, "f2": f2}).to_parquet(f"{sys.argv[1]}/sim.parquet")
pd.read_parquet(f"{sys.argv[1]}/sim.parquet").to_csv(f"{sys.argv[1]}/sim.csv", index=False)   # for R
