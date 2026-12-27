import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
from importlib.metadata import version
from pysyncon import Dataprep, Synth

def prep(df, s):
    units = [u for u in df[s["unit"]].unique() if u != s["treated"]]
    pre = R(s["first"], s["t0"] - 1)
    special = [(v, ys, "mean") for v, ys in s["pred"]] if s["pred"] else [(s["y"], [t], "mean") for t in pre]
    return Dataprep(foo=df, predictors=[], predictors_op="mean", dependent=s["y"], unit_variable=s["unit"], time_variable=s["time"],
                    treatment_identifier=s["treated"], controls_identifier=units, time_predictors_prior=pre, time_optimize_ssr=pre,
                    special_predictors=special)

def fit(kind, **kw):
    def f(df, s):
        d = prep(df, s); m = Synth()
        if kind == "outcomes":                      # every pre-period outcome, equal weight on the raw scale
            if s["pred"]:
                return None
            X0, X1 = d.make_covariate_mats()
            m.fit(d, custom_V=pd.concat([X0, X1], axis=1).var(axis=1).to_numpy())
        else:
            if s["pred"] is None:
                return None
            m.fit(d, **kw)
        Z0, Z1 = d.make_outcome_mats(time_period=sorted(df[s["time"]].unique()))
        g = m._gaps(Z0=Z0, Z1=Z1)
        return dict(att=m.att(time_period=R(s["t0"], int(df[s["time"]].max())))["att"], v=None if kind == "outcomes" else m.V,
                    w=dict(zip(d.controls_identifier, m.W)), gaps={int(k): v for k, v in g.items()})
    return f

run("pysyncon", version("pysyncon"), {"custom_V, all outcomes": fit("outcomes"), "default (Nelder-Mead)": fit("nested"),
    "optim_initial='ols'": fit("nested", optim_initial="ols"),
    "optim_method='BFGS'": fit("nested", optim_method="BFGS", optim_initial="ols")})

# The Basque recipe of the package's own notebook (examples/basque.ipynb): fit judged on 1960-1969 only. The notebook
# also keeps Spain as a whole in the donor pool; it gets weight 0.000 there and is not in our file.
s = dict(SPECS["basque_pred"]); df = load(s); d = prep(df, s); d.time_optimize_ssr = R(1960, 1969)
m = Synth(); m.fit(d, optim_method="Nelder-Mead", optim_initial="equal"); w = m.weights(round=6)
print("NOTEBOOK basque recipe, loss years 1960-1969:", {k: v for k, v in w.items() if v > 1e-4},
      "RMSPE 1960-1969", round(m.loss_V ** 0.5, 6), "ATT 1975-1997", round(m.att(time_period=R(1975, 1997))["att"], 6))
