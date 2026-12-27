"""Heterogeneous effects on the 401(k) data. Usage: run_hte.py <data> statspai|others
1. Best linear projection of the effect on income (in 10,000 dollars), interactive model, shared folds, linear and logistic learners.
2. Causal forests, 2,000 trees, each package's own nuisance models, average effect, three seeds."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
A = pd.DataFrame({"inc10k": PEN["inc"] / 1e4}); Y, D, X = PEN["net_tfa"].to_numpy(), PEN["e401"].to_numpy().astype(int), PEN[XP].to_numpy()
if sys.argv[2] == "statspai":
    import statspai as sp
    m = sp.dml(data=PEN, y="net_tfa", treat="e401", covariates=XP, model="irm", ml_g=LIN(), ml_m=LOGIT(), fold_indices=PEN["fold"].to_numpy())
    for v in ("HC0", "HC1", "HC3"):
        t = sp.best_linear_projection(m, A=A, vce=v); r = t.iloc[-1]
        if v == "HC0": print("NOTE columns", list(t.columns), "rows", list(t.index))
        out("pension", f"StatsPAI_blp_income_{v}", *[float(x) for x in r if isinstance(x, (int, float, np.floating))][:2])
    for s in range(3):
        f = sp.causal_forest(Y=Y, T=D, X=X, n_estimators=2000, random_state=s, n_jobs=2); e = sp.average_treatment_effect(f)
        if s == 0: print("NOTE keys", sorted(e))
        out("pension", f"StatsPAI_causal_forest_ate_seed{s}", e["estimate"], e.get("se", e.get("std_err")))
else:
    import doubleml as dml
    from econml.dr import LinearDRLearner
    from econml.dml import CausalForestDML
    from econml.inference import StatsModelsInferenceDiscrete
    m = dml.DoubleMLIRM(dml.DoubleMLData(PEN[["net_tfa", "e401", *XP]], "net_tfa", "e401", XP), LIN(), LOGIT()); m.set_sample_splitting([splits(PEN)]); m.fit()
    b = m.cate(pd.DataFrame({"const": 1.0, "inc10k": A["inc10k"]}))
    b = b.blp_model[0] if isinstance(b.blp_model, list) else b.blp_model
    out("pension", "DoubleML_blp_income_default", np.asarray(b.params)[1], np.asarray(b.bse)[1])
    class PerArm(RegressorMixin, BaseEstimator):
        def __init__(self, base): self.base = base
        def fit(self, Z, y): self.m_ = [clone(self.base).fit(Z[Z[:, -1] == a, :-1], y[Z[:, -1] == a]) for a in (0, 1)]; return self
        def predict(self, Z): return np.where(Z[:, -1] == 1, self.m_[1].predict(Z[:, :-1]), self.m_[0].predict(Z[:, :-1]))
    e = LinearDRLearner(model_regression=PerArm(LIN()), model_propensity=LOGIT(), min_propensity=0.01, cv=splits(PEN), random_state=0)
    e.fit(Y, D, X=A.to_numpy(), W=PEN[[c for c in XP if c != "inc"]].to_numpy(), inference=StatsModelsInferenceDiscrete(cov_type="HC1"))
    i = e.coef__inference(T=1); out("pension", "EconML_blp_income_HC1", np.ravel(i.point_estimate)[0], np.ravel(i.stderr)[0])
    for s in range(3):
        f = CausalForestDML(discrete_treatment=True, n_estimators=2000, n_jobs=2, random_state=s).fit(Y, D, X=X)
        out("pension", f"EconML_CausalForestDML_ate_seed{s}", np.ravel(f.ate_)[0], np.ravel(f.ate_stderr_)[0])
