import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
import statspai as sp

def make(version):
    def fit(name, df, s):
        kw = {k: s[k] for k in ("fuzzy", "covs", "cluster", "deriv", "p", "kernel", "h", "b", "vce") if k in s}
        r = sp.rdrobust(df, y="y", x="x", c=0, rdrobust_version=version, manipulation_test=False, **kw)
        m = r.model_info; c, rb = m["conventional"], m["robust"]
        two = lambda v: list(v) if isinstance(v, (tuple, list)) else [v, v]
        return dict(h=two(m["bandwidth_h"]), b=two(m["bandwidth_b"]), conv=c["estimate"], se_conv=c["se"],
                    rob=rb["estimate"], se_rob=rb["se"], ci=list(rb["ci"]))
    return fit

run("statspai", sp.__version__, make("4.0.0"))                              # the default convention
run("statspai (rdrobust_version=4.1.1)", sp.__version__, make("4.1.1"))     # the newer R convention
d = sp.rddensity(pd.read_csv(os.path.join(DATA, "senate.csv")), x="x", c=0)
print("DENSITY " + json.dumps(dict(package="statspai", t=float(d.estimate), p=float(d.pvalue),
      h=[float(d.model_info["bandwidth_left"]), float(d.model_info["bandwidth_right"])])))
