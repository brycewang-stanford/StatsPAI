"""Large simulated panels for timing. Usage: python -I make_big.py DATADIR

big.parquet / big.csv    1,000,000 rows: 50,000 firms x 20 years, balanced (easy for every solver)
akm.parquet / akm.csv    1,000,000 rows: 200,000 workers, 20,000 firms, 8 years; each year 5% of
                         workers move to a firm drawn from all firms (few movers, connected network)
akmhard.parquet / .csv   the same, but a mover only reaches one of the 20 nearest firms on a ring, so
                         the network is a long chain. Built to be hard for alternating projections.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

out = Path(sys.argv[1])
rng = np.random.default_rng(20261227)


def finish(ids, fe, cluster_level, name):
    n = len(fe)
    e = rng.normal(size=n) + 0.5 * rng.normal(size=cluster_level.max() + 1)[cluster_level]
    x1 = 0.4 * fe + rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 0.5 * x1 - 0.25 * x2 + fe + e
    cnt = rng.poisson(np.exp(0.2 + 0.2 * x1 - 0.1 * x2 + 0.3 * fe))
    d = pl.DataFrame({**ids, "x1": x1, "x2": x2, "y": y, "cnt": cnt.astype(np.int64)})
    d.write_parquet(out / f"{name}.parquet")
    d.write_csv(out / f"{name}.csv")
    print(name, d.shape)


F, T = 50_000, 20
firm = np.repeat(np.arange(F), T)
year = np.tile(np.arange(T), F)
fe = rng.normal(size=F)[firm] + rng.normal(size=T)[year]
finish({"firm": firm, "year": year}, fe, firm, "big")

W, F, T = 200_000, 20_000, 8


def matched(name, near):
    f = np.empty((W, T), dtype=np.int64)
    f[:, 0] = rng.integers(0, F, W)
    for t in range(1, T):
        move = rng.uniform(size=W) < 0.05
        new = (f[:, t - 1] + rng.integers(-10, 11, W)) % F if near else rng.integers(0, F, W)
        f[:, t] = np.where(move, new, f[:, t - 1])
    keep = np.sort(rng.choice(W * T, 1_000_000, replace=False))
    worker, year, firm = np.repeat(np.arange(W), T)[keep], np.tile(np.arange(T), W)[keep], f.ravel()[keep]
    psi = np.sin(np.arange(F) / 500) + 0.5 * rng.normal(size=F)
    fe = rng.normal(size=W)[worker] + psi[firm] + 0.1 * year
    finish({"worker": worker, "firm": firm, "year": year}, fe, firm, name)


matched("akm", near=False)
matched("akmhard", near=True)
