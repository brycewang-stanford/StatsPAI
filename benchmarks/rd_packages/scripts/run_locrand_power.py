"""Local randomization, power and binomial tests on Senate: the rdpackages ports and StatsPAI."""
import sys, warnings
from importlib.metadata import version
import pandas as pd, rddensity, rdlocrand, rdpower, statspai as sp
s = pd.read_csv(sys.argv[1] + "/senate.csv"); d = s.dropna()
print("== rdlocrand", version("rdlocrand"))
r = rdlocrand.rdrandinf(d["y"], d["x"], wl=-0.75, wr=0.75, reps=10000, quietly=True)
print({k: r[k] for k in r.keys() if k in ("obs.stat", "p.value", "asy.pvalue")} if hasattr(r, "keys") else r)
print("== statspai rdrandinf", sp.__version__)
q = sp.rdrandinf(d, y="y", x="x", wl=-0.75, wr=0.75, n_perms=10000)
print("estimate", q.estimate, "p", q.pvalue, {k: v for k, v in q.model_info.items() if "asy" in k or "p_" in k or k.startswith("n_")})
print("== rdpower", version("rdpower"))
p = rdpower.rdpower(data=d[["y", "x"]], tau=5); print(p)
q = rdpower.rdsampsi(data=d[["y", "x"]], tau=5); print(q)
print("== statspai rdpower")
print(sp.rdpower(tau=5, data=d, y="y", x="x")); print(sp.rdsampsi(tau=5, data=d, y="y", x="x"))
print("== binomial tests, first windows"); b = rddensity.rddensity(s["x"]).bino
print("rddensity", b if not hasattr(b, "head") else b.head(3).to_string())
t = sp.rddensity(s, x="x").model_info["binomial_tests"]; print("statspai", pd.DataFrame(t).head(3).to_string())
