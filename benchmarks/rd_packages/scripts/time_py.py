"""Wall time of one package. Usage: python -I time_py.py <data dir> <package>. Imports and file reading are excluded."""
import json, os, statistics, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
D, P = sys.argv[1], sys.argv[2]
load = lambda n: pd.read_csv(os.path.join(D, n)).dropna()
sen, sim, mor = load("senate.csv"), load("sim100k.csv"), load("mortgages.csv")
f8 = lambda s: np.ascontiguousarray(s, dtype=np.float64)

if P in ("statspai", "statspai-no-density"):
    import statspai as sp
    kw = {} if P == "statspai" else dict(manipulation_test=False)      # the default call also runs a density test
    sharp = lambda d: sp.rdrobust(d, y="y", x="x", c=0, **kw)
    fuzzy = lambda d: sp.rdrobust(d, y="y", x="x", c=0, fuzzy="d", **kw)
    dens = lambda d: sp.rddensity(d, x="x", c=0)
elif P in ("rdrobust", "rdrobust-no-numba"):
    import rddensity, rdrobust
    sharp = lambda d: rdrobust.rdrobust(d["y"], d["x"], c=0)
    fuzzy = lambda d: rdrobust.rdrobust(d["y"], d["x"], c=0, fuzzy=d["d"])
    dens = lambda d: rddensity.rddensity(d["x"], c=0)
    if P != "rdrobust": fuzzy = None
elif P == "diff-diff":
    import diff_diff as dd
    sharp = lambda d: dd.RegressionDiscontinuity().fit(d, outcome="y", running="x")
    fuzzy = lambda d: dd.RegressionDiscontinuity().fit(d, outcome="y", running="x", takeup="d")
    dens = lambda d: dd.RDDensityTest().fit(d, running="x")
elif P == "rdrobust-rust":
    import rdrobust_rust as rr
    sharp = lambda d: rr.rdrobust(f8(d["y"]), f8(d["x"]))
    fuzzy = lambda d: rr.rdrobust(f8(d["y"]), f8(d["x"]), fuzzy=f8(d["d"]))
    dens = None
elif P == "stataflow":
    from stataflow.compat.stata import rdrobust
    sharp = lambda d: rdrobust(d, y="y", x="x", bwselect="mserd")
    fuzzy = dens = None

def bench(name, fn, d, reps):
    if fn is None: return
    ts = []
    for _ in range(reps + 1):
        t = time.perf_counter(); fn(d); ts.append(time.perf_counter() - t)
    print("TIME " + json.dumps(dict(package=P, task=name, first_ms=round(1e3 * ts[0], 2),
          median_ms=round(1e3 * statistics.median(ts[1:]), 2), reps=reps)), flush=True)

bench("sharp, Senate (n = 1,297)", sharp, sen, 20)
bench("density test, Senate", dens, sen, 10)
bench("sharp, simulated (n = 100,000)", sharp, sim, 3)
bench("fuzzy, mortgages (n = 214,144, 84 distinct x)", fuzzy, mor, 3)
