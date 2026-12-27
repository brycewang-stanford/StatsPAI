import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
from importlib.metadata import version
from stataflow.compat.stata import rdrobust

def fit(name, df, s):
    kw = {k: s[k] for k in ("deriv", "p", "kernel", "h", "b", "vce", "fuzzy", "cluster", "covs") if k in s}
    if "cluster" in s: kw["vce"] = "cluster"          # CR1, the variance R uses with cluster=
    if "p" in s: kw["q"] = s["p"] + 1
    if "h" not in s: kw["bwselect"] = "mserd"        # without h or bwselect the wrapper stops with an error
    try:
        r = rdrobust(df, y="y", x="x", c=0.0, **kw)
    except NotImplementedError as e:
        raise NotOffered(str(e))
    c = {row.name: row for row in r.coefficients}
    cv, rb = c["Conventional"], c["Robust"]
    return dict(h=[r.rd.h_left, r.rd.h_right], b=[r.rd.b_left, r.rd.b_right], conv=cv.beta, se_conv=cv.std_err,
                rob=rb.beta, se_rob=rb.std_err, ci=[rb.ci_low, rb.ci_high])

run("stataflow", version("stataflow"), fit)
