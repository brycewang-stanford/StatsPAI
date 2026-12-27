import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
# n_optim is the number of starts. The default of 10 is used with predictors. With 15 to 31 outcomes as predictors one
# start already takes minutes, so those runs use the first (equal weights) start only.
from importlib.metadata import version
from SyntheticControlMethods import Synth

def fit(df, s):
    # The class averages every column over the pre-period, so each predictor goes in as a constant column.
    if s["pred"]:
        X = predictors(df, s)
    else:
        X = wide(df, s).loc[R(s["first"], s["t0"] - 1)]; X.index = [f"y{t}" for t in X.index]
    d = df[[s["unit"], s["time"], s["y"]]].sort_values([s["unit"], s["time"]]).reset_index(drop=True)
    d = pd.concat([d, pd.DataFrame({k: d[s["unit"]].map(X.loc[k]) for k in X.index})], axis=1)
    m = Synth(d, s["y"], s["unit"], s["time"], s["t0"], s["treated"], n_optim=10 if s["pred"] else 1, exclude_columns=[s["y"]], random_seed=0)
    o = m.original_data; g = (o.treated_outcome_all.ravel() - np.asarray(o.synth_outcome).ravel())
    yrs = sorted(d[s["time"]].unique()); big = np.c_[o.treated_covariates, o.control_covariates]
    return dict(att=g[np.array(yrs) >= s["t0"]].mean(), w=dict(zip(o.control_units, o.w.ravel())), v=o.v.ravel() if s["pred"] else None,
                gaps=dict(zip(yrs, g)), sd_of_scaled_predictors_across_units=big.std(axis=1), sd_of_scaled_units_across_predictors=big.std(axis=0)[:5])

SPECS = {k: SPECS[k] for k in ("smoking_pred", "basque_pred", "germany_pred", "basque_out")}
run("SyntheticControlMethods", version("SyntheticControlMethods"), {"Synth": fit})
