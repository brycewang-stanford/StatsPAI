"""Honest (bias-aware) intervals on Senate: rdhonest and StatsPAI. R's numbers come from run_r_extra.R."""
import sys, warnings
warnings.filterwarnings("ignore")
from importlib.metadata import version
import numpy as np, pandas as pd, rdhonest, statspai as sp
d = pd.read_csv(sys.argv[1] + "/senate.csv").dropna()
print("rdhonest", version("rdhonest"), "statspai", sp.__version__)
C = ("estimate", "std.error", "maximum.bias", "conf.low", "conf.high", "bandwidth")
print("columns:", *C)
for kw in ({}, dict(M=0.1), dict(h=10.0), dict(M=0.1, h=10.0), dict(M=0.1, kern="uniform"), dict(M=0.1, kern="uniform", h=10.0)):
    r = rdhonest.rd_honest(Y=d["y"].values, X=d["x"].values, cutoff=0.0, **kw).coefficients.iloc[0]
    s = sp.rd_honest(d, y="y", x="x", c=0, **{("kernel" if k == "kern" else k): v for k, v in kw.items()})
    print(kw or "defaults")
    print("  rdhonest", *[f"{float(r[c]):.9f}" for c in C])
    print("  statspai", *[f"{v:.9f}" for v in (s.estimate, s.se, s.model_info["bias_bound"], *s.ci, s.model_info["bandwidth"])])
