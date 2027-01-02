import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
import statspai as sp

def make(**release):
    def fit(name, df, s):
        kw = {k: s[k] for k in ("fuzzy", "covs", "cluster", "deriv", "p", "kernel", "h", "b", "vce") if k in s}
        r = sp.rdrobust(df, y="y", x="x", c=0, manipulation_test=False, **release, **kw)
        m = r.model_info; c, rb = m["conventional"], m["robust"]
        two = lambda v: list(v) if isinstance(v, (tuple, list)) else [v, v]
        return dict(h=two(m["bandwidth_h"]), b=two(m["bandwidth_b"]), conv=c["estimate"], se_conv=c["se"],
                    rob=rb["estimate"], se_rob=rb["se"], ci=list(rb["ci"]))
    return fit

run("statspai", sp.__version__, make())                                                      # the default, R 4.1.4 since 2.0
run("statspai (rdrobust_version=4.0.0)", sp.__version__, make(rdrobust_version="4.0.0"))     # the default before 2.0
d = sp.rddensity(pd.read_csv(os.path.join(DATA, "senate.csv")), x="x", c=0)
print("DENSITY " + json.dumps(dict(package="statspai", t=float(d.estimate), p=float(d.pvalue),
      h=[float(d.model_info["bandwidth_left"]), float(d.model_info["bandwidth_right"])])))
