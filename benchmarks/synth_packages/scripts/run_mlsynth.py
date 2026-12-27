import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
from importlib.metadata import version
from mlsynth import VanillaSC

def fit(**kw):
    def f(df, s):
        a = {}
        if s["pred"]:                              # each predictor as a constant column (the same means every package gets)
            X = predictors(df, s); df = df[[s["unit"], s["time"], s["y"], "treated"]].copy()
            cols = [c.replace(".", "_") for c in X.index]
            for c, k in zip(cols, X.index):
                df[c] = df[s["unit"]].map(X.loc[k])
            a = dict(covariates=cols)
        elif kw:
            return None
        r = VanillaSC(dict(df=df, outcome=s["y"], treat="treated", unitid=s["unit"], time=s["time"], display_graphs=False,
                           inference=False, **a, **kw)).fit()
        w = r.weights.donor_weights; yrs = sorted(df[s["time"]].unique()); Y = wide(df, s)
        g = Y[s["treated"]] - sum(v * Y[k] for k, v in w.items())
        extra = {}
        ss = getattr(r.weights, "summary_stats", None) or {}
        v = ss.get("predictor_weights") or getattr(r.weights, "predictor_weights", None)
        if isinstance(v, dict):
            v = list(v.values())
        return dict(att=r.effects.att, w=w, v=v, gaps={int(t): g.loc[t] for t in yrs}, **extra)
    return f

run("mlsynth", version("mlsynth"), {"default": fit(), "backend='malo'": fit(backend="malo")})
