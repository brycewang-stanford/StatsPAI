"""Wall time of one package. Usage: time_one.py DATA_DIR PACKAGE
card:  2SLS, two instruments, 3,010 rows, HC1. First call, then the median of 15 more.
big:   2SLS, two instruments, 5 controls, 500,000 simulated rows, no fixed effects, HC1. Median of 3 after one warm-up.
bigfe: the same with two absorbed fixed effects (10,000 and 50 levels), clustered on the first. Median of 3 after one warm-up.
Data are loaded beforehand and imports are excluded. Each call is what a user would write, so packages that compute
diagnostics during the fit are charged for them; the "bare" rows switch those off where the package allows it."""
import statistics, sys, tempfile, time, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
DATA, PKG = sys.argv[1], sys.argv[2]
XS = ["exper", "expersq", "black", "south", "smsa"]; X = " + ".join(XS); BX = [f"x{i}" for i in range(1, 6)]; B = " + ".join(BX)
card, sim = pd.read_csv(f"{DATA}/card.csv"), pd.read_parquet(f"{DATA}/sim.parquet")
jobs = {}
if PKG == "statspai":
    import statspai as sp
    jobs["card"] = lambda: sp.ivreg(f"lwage ~ (educ ~ nearc2 + nearc4) + {X}", data=card, robust="hc1")
    jobs["card bare"] = lambda: sp.iv(f"lwage ~ (educ ~ nearc2 + nearc4) + {X}", data=card, robust="hc1", augmented_diagnostics=False)
    jobs["big"] = lambda: sp.ivreg(f"y ~ (d ~ z1 + z2) + {B}", data=sim, robust="hc1")
    jobs["big bare"] = lambda: sp.iv(f"y ~ (d ~ z1 + z2) + {B}", data=sim, robust="hc1", augmented_diagnostics=False)
    jobs["bigfe"] = lambda: sp.ivreg(f"y ~ (d ~ z1 + z2) + {B}", data=sim, absorb=["f1", "f2"], cluster="f1")
    jobs["bigfe bare"] = lambda: sp.feols(f"y ~ {B} | f1 + f2 | d ~ z1 + z2", data=sim, vcov={"CRV1": "f1"})
elif PKG == "linearmodels":
    from linearmodels.iv import IV2SLS
    jobs["card"] = lambda: IV2SLS.from_formula(f"lwage ~ 1 + {X} + [educ ~ nearc2 + nearc4]", card).fit(cov_type="robust", debiased=True)
    jobs["big"] = lambda: IV2SLS.from_formula(f"y ~ 1 + {B} + [d ~ z1 + z2]", sim).fit(cov_type="robust", debiased=True)
elif PKG == "pyfixest":
    import pyfixest as pf
    jobs["card"] = lambda: pf.feols(f"lwage ~ {X} + [educ ~ nearc2 + nearc4]", card, vcov="hetero")
    jobs["big"] = lambda: pf.feols(f"y ~ {B} + [d ~ z1 + z2]", sim, vcov="hetero")
    jobs["bigfe"] = lambda: pf.feols(f"y ~ {B} + [d ~ z1 + z2] | f1 + f2", sim, vcov={"CRV1": "f1"})
elif PKG == "hdfe-stream":
    import polars as pl
    from hdfe_stream import feols_stream
    kw = dict(workdir=tempfile.mkdtemp(), verbose=False); pc, ps = pl.from_pandas(card), pl.from_pandas(sim)
    jobs["card"] = lambda: feols_stream(f"lwage ~ {X} | educ ~ nearc2 + nearc4", pc, vcov="hetero", **kw).iv_diag
    jobs["big"] = lambda: feols_stream(f"y ~ {B} | d ~ z1 + z2", ps, vcov="hetero", **kw).iv_diag
    jobs["bigfe"] = lambda: feols_stream(f"y ~ {B} | f1 + f2 | d ~ z1 + z2", ps, vcov={"CRV1": "f1"}, **kw).iv_diag
elif PKG == "spreg":
    import spreg
    a = lambda d, c: d[c].to_numpy(float)
    jobs["card"] = lambda: spreg.TSLS(a(card, ["lwage"]), a(card, XS), a(card, ["educ"]), a(card, ["nearc2", "nearc4"]), robust="white", sig2n_k=True)
elif PKG == "statsmodels":
    from statsmodels.sandbox.regression.gmm import IV2SLS
    def f(d, y, x, e, z):
        one = np.ones(len(d)); C = np.column_stack([one, d[x]])
        return IV2SLS(d[y].to_numpy(), np.column_stack([C, d[e]]), np.column_stack([C, d[z]])).fit()       # iid SE only
    jobs["card"] = lambda: f(card, "lwage", XS, "educ", ["nearc2", "nearc4"])
    jobs["big"] = lambda: f(sim, "y", BX, "d", ["z1", "z2"])
elif PKG == "crabbymetrics":
    import crabbymetrics as cm
    def g(d, y, x, e, z):
        m = cm.TwoSLS(); m.fit(d[[e]].to_numpy(float), d[x].to_numpy(float), d[z].to_numpy(float), d[y].to_numpy(float)); return m.summary()
    jobs["card"] = lambda: g(card, "lwage", XS, "educ", ["nearc2", "nearc4"])
    jobs["big"] = lambda: g(sim, "y", BX, "d", ["z1", "z2"])
elif PKG == "ivmodels":
    from ivmodels import KClass
    def h(d, y, x, e, z):
        return KClass("tsls").fit(d[[e]].to_numpy(float), d[y].to_numpy(float), Z=d[z].to_numpy(float), C=d[x].to_numpy(float))  # point estimate only
    jobs["card"] = lambda: h(card, "lwage", XS, "educ", ["nearc2", "nearc4"])
    jobs["big"] = lambda: h(sim, "y", BX, "d", ["z1", "z2"])

def clock(f):
    t = time.perf_counter(); f(); return 1000 * (time.perf_counter() - t)
for k, job in jobs.items():
    reps = 15 if k.startswith("card") else 3
    first = clock(job); ts = [clock(job) for _ in range(reps)]
    print(f"TIME {PKG:14s} {k:11s} first {first:9.1f} ms  median {statistics.median(ts):9.1f}  min {min(ts):9.1f}  max {max(ts):9.1f}")
