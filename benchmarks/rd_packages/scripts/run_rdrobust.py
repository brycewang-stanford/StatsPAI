import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
from importlib.metadata import version
import rddensity, rdrobust

def fit(name, df, s):
    kw = {k: s[k] for k in ("deriv", "p", "kernel", "h", "b", "vce") if k in s}
    if "fuzzy" in s: kw["fuzzy"] = df[s["fuzzy"]]
    if "cluster" in s: kw["cluster"] = df[s["cluster"]]
    if "covs" in s: kw["covs"] = df[s["covs"]]
    r = rdrobust.rdrobust(df["y"], df["x"], c=0, **kw)
    c, se = r.coef.iloc[:, 0], r.se.iloc[:, 0]
    return dict(h=list(r.bws.iloc[0]), b=list(r.bws.iloc[1]), conv=c.iloc[0], se_conv=se.iloc[0],
                rob=c.iloc[2], se_rob=se.iloc[2], ci=list(r.ci.iloc[2]))

run("rdrobust", version("rdrobust"), fit)
d = rddensity.rddensity(pd.read_csv(os.path.join(DATA, "senate.csv"))["x"], c=0)
print("DENSITY " + json.dumps(dict(package="rddensity " + version("rddensity"), t=float(d.test["t_jk"]),
      p=float(d.test["p_jk"]), h=[float(d.h["left"]), float(d.h["right"])])))
