import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
from importlib.metadata import version
import numpy as np, rdrobust_rust as rr

def fit(name, df, s):
    df = df.dropna(subset=["y", "x"] + s.get("covs", []))      # the package has no missing-value handling
    a = lambda v: np.ascontiguousarray(v, dtype=np.float64)
    kw = {k: s[k] for k in ("deriv", "p", "kernel", "h", "b", "vce") if k in s}
    if "p" in s: kw["q"] = s["p"] + 1
    if "fuzzy" in s: kw["fuzzy"] = a(df[s["fuzzy"]])
    if "cluster" in s: kw["cluster"] = a(df[s["cluster"]])
    if "covs" in s: kw["covs"] = a(df[s["covs"]])
    r = rr.rdrobust(a(df["y"]), a(df["x"]), c=0.0, **kw)
    b = np.asarray(r["bws"])
    return dict(h=list(b[0]), b=list(b[1]), conv=r["coef"][0], se_conv=r["se"][0], rob=r["coef"][2],
                se_rob=r["se"][2], ci=list(r["ci"][2]))

run("rdrobust-rust", version("rdrobust-rust"), fit)
