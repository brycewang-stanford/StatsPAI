import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness.py"), encoding="utf-8").read())
import causalpy as cp

def ols(df, s):
    if s["pred"]:
        return None
    Y = wide(df, s); Y.columns.name = None; don = [u for u in Y if u != s["treated"]]
    r = cp.SyntheticControl(Y.copy(), s["t0"], control_units=don, treated_units=[s["treated"]], model=cp.skl_models.WeightedProportion())
    w = np.asarray(r.model.coef_).ravel()
    return dict(att=float(np.asarray(r.post_impact).mean()), w=dict(zip(don, w)))

def bayes(df, s):
    if s["pred"]:
        return None
    Y = wide(df, s); Y.columns.name = None; don = [u for u in Y if u != s["treated"]]
    r = cp.SyntheticControl(Y.copy(), s["t0"], control_units=don, treated_units=[s["treated"]], model=cp.pymc_models.WeightedSumFitter(
        sample_kwargs=dict(chains=2, cores=1, draws=1000, tune=1000, random_seed=1, progressbar=False, target_accept=0.95)))
    post = r.idata.posterior["beta"]; w = np.asarray(post.mean(dim=("chain", "draw"))).ravel()
    a = r.post_impact.mean("obs_ind").values.ravel(); import arviz as az
    return dict(att=a.mean(), w=dict(zip(don, w)), att_sd=a.std(), att_95=np.quantile(a, [.025, .975]),
                max_rhat=float(np.asarray(az.rhat(r.idata, var_names=["beta"])["beta"]).max()), divergences=int(r.idata.sample_stats["diverging"].sum()))

run("CausalPy", cp.__version__, {"WeightedProportion (least squares)": ols, "WeightedSumFitter (posterior mean)": bayes})
