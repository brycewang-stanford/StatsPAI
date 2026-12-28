import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
import statspai as sp

def fit(**kw):
    def f(df, s):
        if s["pred"] is None and kw:
            return None
        if s["pred"]:
            kw2 = dict(kw, special_predictors=[(v, ys if len(ys) > 1 else ys[0], "mean") for v, ys in s["pred"]])
        else:
            kw2 = {}
        r = sp.synth(df, outcome=s["y"], unit=s["unit"], time=s["time"], treated_unit=s["treated"], treatment_time=s["t0"],
                     placebo=False, **kw2)
        m = r.model_info; w = m["weights"]; g = m["gap_table"]
        v = m.get("v_weights")
        if isinstance(v, pd.DataFrame):
            v = v.iloc[:, -1].tolist()
        elif isinstance(v, dict):
            v = list(v.values())
        return dict(att=r.estimate, w=dict(zip(w["unit"], w["weight"])), v=v,
                    gaps=dict(zip(g["time"].astype(int), g["gap"])))
    return f

run("StatsPAI", sp.__version__, {"default": fit(), "v_method='regression'": fit(v_method="regression"),
                                 "v_search='multistart'": fit(v_search="multistart")})   # the default up to 1.65
