"""Placebo tests, ridge-augmented SC, prediction intervals and factor models. Usage: run_extra.py <data> <package>
PLACEBO  in-space placebo test of classic SC on Proposition 99, weights fitted to all pre-1989 outcomes, post/pre RMSPE ratio
ASCM     ridge-augmented SC on the same panel      PI  prediction intervals, German reunification      FACTOR  interactive fixed effects"""
import json, os, sys, time, traceback, warnings
import numpy as np, pandas as pd
from importlib.metadata import version
warnings.simplefilter("ignore")
D, pkg = sys.argv[1], sys.argv[2]
d = pd.read_csv(os.path.join(D, "smoking.csv")); g = pd.read_csv(os.path.join(D, "germany.csv"))
XS = ["lnincome", "retprice", "age15to24", "beer"]; PRE, POST = list(range(1970, 1989)), list(range(1989, 2001))
CT = [c for c in g.country.unique() if c != "West Germany"]

def show(kind, label, f):
    t = time.time()
    try:
        out = f()
    except Exception as e:
        out = f"{type(e).__name__}: {str(e)[:200]}"; traceback.print_exc()
    print(kind, pkg, version(pkg) if pkg not in ("check",) else "", "|", label, "|", out, "|", "minutes" if time.time() - t > 60 else "seconds", flush=True)

def path(e, y=(1991, 2003)):
    """e: DataFrame indexed by year with lower / upper bounds of the effect"""
    return f"effect 1991 [{e.lo[1991]:.4f}, {e.hi[1991]:.4f}] effect 2003 [{e.lo[2003]:.4f}, {e.hi[2003]:.4f}] mean width {(e.hi - e.lo).mean():.4f}"

def parts(rho, var):
    v = np.ravel(np.asarray(var, float)); return f" rho {float(rho):.6f} out-of-sample variance 1991 {v[0]:.5g}, 1995 {v[4]:.5g}, 2001 {v[10]:.5g}, 2003 {v[12]:.5g}"

if pkg == "check":                                    # every placebo solved as an exact quadratic program
    import cvxpy as cp
    Y = d.pivot(index="year", columns="state", values="cigsale")
    def ratio(u, drop=()):
        don = [c for c in Y if c != u and c not in drop]; A, b = Y.loc[PRE, don].to_numpy(), Y.loc[PRE, u].to_numpy(); w = cp.Variable(len(don), nonneg=True)
        cp.Problem(cp.Minimize(cp.sum_squares(b - A @ w)), [cp.sum(w) == 1]).solve(solver=cp.CLARABEL)
        e = Y[u] - Y[don] @ w.value; return float(np.sqrt((e[POST] ** 2).mean() / (e[PRE] ** 2).mean()))
    for label, drop in (("California left out of the placebo donor pools", ("California",)), ("California kept in the placebo donor pools", ())):
        r = pd.Series({u: ratio(u, () if u == "California" else drop) for u in Y}).sort_values(ascending=False)
        show("PLACEBO", label, lambda: f"ratio {r['California']:.4f} rank {list(r.index).index('California') + 1} of {len(r)} p {(r >= r['California']).mean():.4f} | larger: " +
             ", ".join(f"{k} {v:.2f}" for k, v in r.items() if v > r["California"]))
elif pkg == "statspai":
    import statspai as sp
    k = dict(outcome="cigsale", unit="state", time="year", treated_unit="California", treatment_time=1989)
    def pl():
        r = sp.synth(d, **k); return f"p {r.pvalue:.4f} | {({a: b for a, b in r.model_info.items() if 'ratio' in a and np.isscalar(b)})}"
    show("PLACEBO", "sp.synth default, no predictors", pl)
    f = lambda **a: (lambda r: f"lambda {r.model_info['ridge_lambda']:.6f} ATT {r.estimate:.6f}")(sp.augsynth(d, **k, placebo=False, **a))
    show("ASCM", "lambda by CV", f); show("ASCM", "lambda = 100", lambda: f(ridge_lambda=100)); show("ASCM", "lambda = 1000", lambda: f(ridge_lambda=1000))
    show("ASCM", "lambda = 1000, unit intercept", lambda: f(ridge_lambda=1000, fixedeff=True))
    show("ASCM", "lambda = 1000, four covariates", lambda: f(ridge_lambda=1000, covariates=XS))
    def pi(seed):
        r = sp.scpi(g, outcome="gdp", unit="country", time="year", treated_unit="West Germany", treatment_time=1991, seed=seed, sims=1000)
        e = r.detail if isinstance(r.detail, pd.DataFrame) else r.model_info["period_results"]
        lo = [c for c in e if "low" in c.lower()][0]; hi = [c for c in e if "up" in c.lower() or "high" in c.lower()][0]
        return path(e.set_index(e["time"].astype(int)).rename(columns={lo: "lo", hi: "hi"})) + parts(r.model_info["rho"], r.model_info["e_var"])
    for i in (1, 2, 3):
        show("PI", f"seed {i}", lambda: pi(i))
    for r in (1, 2, 3):
        show("FACTOR", f"r = {r}, treated_unit", lambda: f"ATT {sp.gsynth(d, **k, n_factors=r, placebo=False).estimate:.6f}")
        show("FACTOR", f"r = {r}, treat=", lambda: f"ATT {sp.gsynth(d, outcome='cigsale', unit='state', time='year', treat='treated', n_factors=r, inference='none').estimate:.6f}")
elif pkg == "diff-diff":
    import diff_diff as dd
    def pl():
        r = dd.SyntheticControl(v_method="custom", custom_v=np.ones(19), standardize="none", seed=0).fit(d, outcome="cigsale", treatment="treated", unit="state", time="year")
        r.in_space_placebo(); return f"ratio {r.rmspe_ratio:.4f} p {r.placebo_p_value:.4f} placebos {r.n_placebos}"
    show("PLACEBO", "in_space_placebo()", pl)
elif pkg == "mlsynth":
    from mlsynth import VanillaSC
    def fit(df=d, y="cigsale", u="state", **a):
        return VanillaSC(dict(df=df, outcome=y, treat="treated", unitid=u, time="year", display_graphs=False, **a)).fit()
    show("PLACEBO", "VanillaSC default", lambda: (lambda r: f"p {r.inference.p_value}")(fit()))
    f = lambda **a: (lambda r: f"ATT {r.effects.att:.6f}")(fit(augment="ridge", inference=False, **a))
    show("ASCM", "lambda by CV", f); show("ASCM", "lambda = 100", lambda: f(ridge_lambda=100)); show("ASCM", "lambda = 1000", lambda: f(ridge_lambda=1000))
    show("ASCM", "lambda = 1000, four covariates", lambda: f(ridge_lambda=1000, covariates=XS))
    const = d.assign(**{x: d.state.map(d[d.year < 1989].groupby("state")[x].mean()) for x in XS})      # each covariate's own pre-1989 mean
    show("ASCM", "lambda = 1000, four covariates, passed as pre-1989 means", lambda: f(df=const, ridge_lambda=1000, covariates=XS))
    def pi(i):
        r = fit(g, "gdp", "country", inference="scpi", scpi_sims=1000, seed=i); q = r.inference.details
        return path(pd.DataFrame(dict(lo=np.array(q["pi_lower"]), hi=np.array(q["pi_upper"])), index=[int(t) for t in q["periods"]]))
    for i in (1, 2, 3):
        show("PI", f"seed {i}", lambda: pi(i))
elif pkg == "augsynth-py":
    import polars as pl
    from augsynth_py import AugSynth, Synth, placebo_in_space
    q = pl.DataFrame({c: d[c].to_list() for c in ("state", "year", "cigsale")}); k = dict(unit="state", time="year", outcome="cigsale", treated="California", treatment_time=1989)
    show("PLACEBO", "placebo_in_space(Synth(fixedeff=False))", lambda: (lambda r: f"ratio {r.statistic:.4f} p {r.pvalue:.4f}")(placebo_in_space(Synth(fixedeff=False).fit(q, **k))))
    f = lambda **a: (lambda m: f"lambda {m.lambda_:.6f} ATT {m.att_:.6f}")(AugSynth(**a).fit(q, **k))
    show("ASCM", "default (unit intercept), lambda by CV", f); show("ASCM", "fixedeff=False, lambda by CV", lambda: f(fixedeff=False))
    show("ASCM", "lambda = 100", lambda: f(fixedeff=False, lambda_=100.)); show("ASCM", "lambda = 1000", lambda: f(fixedeff=False, lambda_=1000.))
    show("ASCM", "lambda = 1000, unit intercept", lambda: f(lambda_=1000.))
elif pkg == "pysyncon":
    from pysyncon import AugSynth, Dataprep, Synth
    from pysyncon.utils import PlaceboTest
    prep = lambda p: Dataprep(foo=d, predictors=p, predictors_op="mean", dependent="cigsale", unit_variable="state", time_variable="year", treatment_identifier="California",
                              controls_identifier=[s for s in d.state.unique() if s != "California"], time_predictors_prior=PRE, time_optimize_ssr=PRE,
                              special_predictors=[] if p else [("cigsale", [t], "mean") for t in PRE])
    def pt():
        p = prep([]); X0, X1 = p.make_covariate_mats(); t = PlaceboTest()
        t.fit(p, Synth(), scm_options=dict(custom_V=pd.concat([X0, X1], axis=1).var(axis=1).to_numpy()), max_workers=2, verbose=False); return f"p {t.pvalue(treatment_time=1989):.4f}"
    def f(cov=False, **a):
        m = AugSynth(); m.fit(prep(XS), use_covariates=cov, **a); return f"lambda {m.lambda_:.6f} ATT {m.att(time_period=POST)['att']:.6f}"
    if __name__ == "__main__":
        show("PLACEBO", "PlaceboTest with custom_V", pt)
        show("ASCM", "lambda by CV", f); show("ASCM", "lambda = 100", lambda: f(lambda_=100.)); show("ASCM", "lambda = 1000", lambda: f(lambda_=1000.))
        show("ASCM", "lambda = 1000, four covariates", lambda: f(True, lambda_=1000.))
elif pkg == "scpi_pkg":
    from scpi_pkg.scdata import scdata
    from scpi_pkg.scpi import scpi
    g["year"] = g["year"].astype("int64")
    q = scdata(df=g, id_var="country", time_var="year", outcome_var="gdp", period_pre=np.arange(1960, 1991), period_post=np.arange(1991, 2004), unit_tr="West Germany", unit_co=CT, verbose=False)
    def pi(i):
        np.random.seed(i); r = scpi(q, w_constr={"name": "simplex"}, e_method="gaussian", sims=1000, cores=1, verbose=False)
        b = r.CI_all_gaussian.to_numpy(float); y = np.asarray(r.Y_post, float).ravel(); return path(pd.DataFrame(dict(lo=y - b[:, 1], hi=y - b[:, 0]), index=range(1991, 2004))) + parts(list(r.rho.values())[0], r.e_var)
    for i in (1, 2, 3):
        show("PI", f"seed {i}", lambda: pi(i))
elif pkg == "causaltensor":
    from causaltensor.cauest.OLSSyntheticControl import OLSSCPanelSolver
    def pl():
        w = lambda v: d.pivot(index="state", columns="year", values=v).to_numpy(float)
        r = OLSSCPanelSolver(w("cigsale"), w("treated"), pval=True).fit(); return f"{r.inference_method}: {r.individual_te}"
    show("PLACEBO", "OLSSCPanelSolver(pval=True)", pl)
elif pkg == "SparseSC":
    import SparseSC
    Y = d.pivot(index="state", columns="year", values="cigsale"); t = np.where(Y.index == "California", float(PRE[-1] - 1970 + 1), np.nan)
    def f(**a):
        r = SparseSC.estimate_effects(Y.to_numpy(float), t, **a); p = r.pl_res_post
        return f"ATT {float(np.ravel(p.avg_joint_effect.effect)[0]) if hasattr(p, 'avg_joint_effect') else float(np.ravel(p.effect_vec.effect).mean()):.6f} p {p.avg_joint_effect.p if hasattr(p, 'avg_joint_effect') else p}"
    show("SPARSE", "estimate_effects, fast=True", f); show("SPARSE", "estimate_effects, fast=False", lambda: f(fast=False, max_n_pl=200))
