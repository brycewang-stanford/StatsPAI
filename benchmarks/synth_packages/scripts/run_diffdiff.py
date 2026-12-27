import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
import diff_diff as dd

def fit(outcomes=False, **kw):
    def f(df, s):
        pre = R(s["first"], s["t0"] - 1)
        if outcomes:
            if s["pred"]:
                return None
            k = dict(v_method="custom", custom_v=np.ones(len(pre)), standardize="none"); a = {}
        else:
            k = kw; a = {}
            if s["pred"]:
                a = dict(special_predictors=[(v, ys, "mean") for v, ys in s["pred"]])
        r = dd.SyntheticControl(**k).fit(df, outcome=s["y"], treatment="treated", unit=s["unit"], time=s["time"], **a)
        g = {int(t): v for t, v in r.gap_path.items()}
        return dict(att=r.att, w=r.donor_weights, v=list(r.v_weights.values()) if s["pred"] else None, gaps=g, own_rmspe=r.pre_rmspe)
    return f

run("diff-diff", dd.__version__, {"custom V, all outcomes": fit(outcomes=True), "default (nested)": fit(seed=0),
                                  "n_starts=20": fit(seed=0, n_starts=20)})
