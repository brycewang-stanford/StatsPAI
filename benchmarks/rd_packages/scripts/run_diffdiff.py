import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
import diff_diff as dd

def fit(name, df, s):
    if "cluster" in s: raise NotOffered("no cluster-robust variance")
    if "deriv" in s: raise NotOffered("no kink estimand")
    if s.get("vce", "nn") != "nn": raise NotOffered("only the nearest-neighbour variance")
    kw = {k: s[k] for k in ("p", "kernel", "h", "b") if k in s}
    r = dd.RegressionDiscontinuity(cutoff=0.0, **kw).fit(df, outcome="y", running="x", takeup=s.get("fuzzy"),
                                                         covariates=s.get("covs"))
    return dict(h=[r.h_left, r.h_right], b=[r.b_left, r.b_right], conv=r.att_conventional,
                se_conv=r.se_conventional, rob=r.att, se_rob=r.se, ci=list(r.conf_int))

run("diff-diff", dd.__version__, fit)
d = dd.RDDensityTest().fit(pd.read_csv(os.path.join(DATA, "senate.csv")), running="x")
print("DENSITY " + json.dumps(dict(package="diff-diff", t=float(d.t_stat), p=float(d.p_value), h=[float(d.h_left), float(d.h_right)])))
