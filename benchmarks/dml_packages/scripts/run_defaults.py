"""Each package with its own defaults, ten seeds. Usage: run_defaults.py <data> <package> [seeds]
Seeds change the sample split and any randomness in the learner. DoubleML has no default learner, so it gets a random forest and a lasso."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import time, logging; logging.disable(logging.CRITICAL)
from sklearn.linear_model import LassoCV
which, S = sys.argv[2], range(int(sys.argv[3]) if len(sys.argv) > 3 else 10)
def run(case, key, f):
    b, s, t0 = [], [], time.time()
    for k in S:
        np.random.seed(k)
        try: x = f(k)
        except Exception as e: print(f"ERROR {case} {key} seed {k} {type(e).__name__}: {str(e).strip()[:300]!r}"); return
        b.append(float(x[0])); s.append(float(x[1]))
        print(f"SEED {case} {key} {k} {b[-1]:.8g} {s[-1]:.8g}", flush=True)
    print(f"SUMMARY {case} {key} n={len(b)} mean={np.mean(b):.6g} min={min(b):.6g} max={max(b):.6g} mean_se={np.mean(s):.6g} range_over_se={(max(b) - min(b)) / np.mean(s):.3f}", flush=True)
    print(f"{key} {case}: {time.time() - t0:.0f}s", file=sys.stderr)
LASSO = lambda: make_pipeline(StandardScaler(), LassoCV(random_state=0))
for case in ("pension", "sim"):
    df, y, d, x = CASES[case]; Y, D, X = df[y].to_numpy(), df[d].to_numpy().astype(int), df[x].to_numpy()
    if which == "statspai":
        import statspai as sp
        kw = dict(data=df, y=y, treat=d, covariates=x); r = lambda m: (m.estimate, m.se)
        run(case, "StatsPAI_plr_default", lambda k: r(sp.dml(**kw, model="plr", random_state=k)))
        run(case, "StatsPAI_irm_default", lambda k: r(sp.dml(**kw, model="irm", random_state=k)))
        run(case, "StatsPAI_plr_rf", lambda k: r(sp.dml(**kw, model="plr", ml_g=RF(), ml_m=RFC(), random_state=k)))
    if which == "doubleml":
        import doubleml as dml
        M = dml.DoubleMLData(df[[y, d, *x]], y, d, x); r = lambda m: (m.fit().coef[0], m.se[0])
        run(case, "DoubleML_plr_lasso", lambda k: r(dml.DoubleMLPLR(M, LASSO(), LASSO())))
        run(case, "DoubleML_plr_rf", lambda k: r(dml.DoubleMLPLR(M, RF(), RFC())))
        if case == "pension": run(case, "DoubleML_plr_rf_10_repeats", lambda k: r(dml.DoubleMLPLR(M, RF(), RFC(), n_rep=10)))
        run(case, "DoubleML_irm_rf", lambda k: r(dml.DoubleMLIRM(M, RF(), RFC())))
    if which == "econml":
        from econml.dml import LinearDML
        from econml.dr import LinearDRLearner
        def r(m, **t): i = m.intercept__inference(**t); return np.ravel(i.point_estimate)[0], np.ravel(i.stderr)[0]
        run(case, "EconML_LinearDML_default", lambda k: r(LinearDML(discrete_treatment=True, random_state=k).fit(Y, D, X=None, W=X)))
        run(case, "EconML_LinearDRLearner_default", lambda k: r(LinearDRLearner(random_state=k).fit(Y, D, X=None, W=X), T=1))
    if which == "econml_repeats" and case == "pension":   # five folds, five repeats, median: is the default's spread the splits?
        from econml.dml import LinearDML
        def r5(k): i = LinearDML(discrete_treatment=True, cv=5, mc_iters=5, mc_agg="median", random_state=k).fit(Y, D, X=None, W=X).intercept__inference(); return np.ravel(i.point_estimate)[0], np.ravel(i.stderr)[0]
        S = range(5); run(case, "EconML_LinearDML_cv5_mc_iters5", r5)
    if which == "causalml":
        from causalml.inference.meta import XGBRRegressor
        def r(k): a, lo, hi = XGBRRegressor(random_state=k).estimate_ate(X, D, Y); return a[0], (hi[0] - lo[0]) / 3.92
        run(case, "CausalML_XGBRRegressor_default", r)
    if which == "causalis":
        from causalis.data_contracts import CausalData
        from causalis.scenarios.unconfoundedness import IRM
        C = CausalData.from_df(df[[y, d, *x]].astype({d: int}), treatment=d, outcome=y, confounders=x)
        def r(k): m = IRM(C, random_state=k).fit(); m.estimate(score="ATE"); return m.coef_[0], m.se_[0]
        run(case, "Causalis_IRM_default", r)
