"""Does the option exist and run? Usage: probe_features.py <data> statspai|doubleml|econml|causalis|causalml"""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
which = sys.argv[2]; rng = np.random.default_rng(0)
def probe(name, f):
    np.random.seed(0)
    try: r = f(); print("OK  ", which, "|", name, "|", " ".join(str(r).split())[:150], flush=True)
    except Exception as e: print("NO  ", which, "|", name, "|", type(e).__name__, " ".join(str(e).split())[:230], flush=True)
S = SIM.assign(z1=SIM.d + rng.normal(size=len(SIM)), z2=SIM.d + rng.normal(size=len(SIM)), arm=np.arange(len(SIM)) % 3, w=1.0 + (np.arange(len(SIM)) % 2), g2=np.arange(len(SIM)) % 40)
C2 = CLU.assign(h=np.arange(len(CLU)) % 40); Y, X = S["y"].to_numpy(), S[X5].to_numpy()
if which == "statspai":
    import statspai as sp
    kw = dict(data=S, y="y", treat="d", covariates=X5, ml_g=LIN(), ml_m=LIN())
    probe("two instruments, PLIV", lambda: sp.dml(**kw, model="pliv", instrument=["z1", "z2"], ml_r=LIN()).estimate)
    probe("fold_indices, IRM", lambda: sp.dml(**{**kw, "ml_m": LOGIT()}, model="irm", fold_indices=S.fold.to_numpy()).estimate)
    probe("two-way clusters, PLR", lambda: sp.dml(data=C2, y="y", treat="d1", covariates=X5, ml_g=LIN(), ml_m=LIN(), cluster=["g", "h"]).se)
    probe("three-arm treatment in sp.dml", lambda: sp.dml(**{**kw, "treat": "arm", "ml_m": LOGIT()}, model="irm").estimate)
    probe("three-arm treatment, sp.multi_treatment", lambda: sp.multi_treatment(S, y="y", treat="arm", covariates=X5, outcome_model="linear", n_bootstrap=20).estimate)
    probe("survey weights, PLR", lambda: sp.dml(**kw, sample_weight="w").estimate)
    probe("IV-type score, PLR", lambda: sp.dml(**kw, score="IV-type").estimate)
    probe("stacked learners, PLR", lambda: sp.dml(**{**kw, "ml_g": ["lasso", "linear"], "ml_m": ["lasso", "linear"]}).model_info["stacking"].keys())
    probe("stacked learners, IRM", lambda: sp.dml(**{**kw, "ml_g": ["lasso", "linear"], "ml_m": "logistic"}, model="irm").estimate)
    probe("out-of-fold predictions kept", lambda: list(sp.dml(**kw, store_oof=True).get_residuals().columns))
    probe("sensitivity benchmark", lambda: sp.dml_sensitivity(sp.dml(**kw), benchmark_covariates=["x1"]).benchmarks)
    L = DID.assign(id=range(len(DID))).melt(id_vars=["id", "d", *X4], value_vars=["y0", "y1"], var_name="t", value_name="y"); L["t"] = (L.t == "y1").astype(int)
    probe("panel PLR with fixed effects, sp.dml_panel", lambda: sp.dml_panel(C2.assign(t=C2.groupby("g").cumcount()), y="y", treat="d1", covariates=X5, unit="g", ml_g=LIN(), ml_m=LIN()).summary()[:60])
if which == "doubleml":
    import doubleml as dml
    D = lambda **k: dml.DoubleMLData(S, "y", "d", X5, **k)
    probe("two instruments, PLIV", lambda: dml.DoubleMLPLIV(D(z_cols=["z1", "z2"]), LIN(), LIN(), LIN()).fit().coef)
    probe("two-way clusters, PLR", lambda: dml.DoubleMLPLR(dml.DoubleMLData(C2, "y", "d1", X5, cluster_cols=["g", "h"]), LIN(), LIN()).fit().se)
    probe("three-arm treatment, APOS", lambda: dml.DoubleMLAPOS(dml.DoubleMLData(S, "y", "arm", X5), LIN(), LOGIT(), treatment_levels=[0, 1, 2]).fit().causal_contrast(reference_levels=0).thetas)
    probe("external predictions, PLR", lambda: dml.DoubleMLPLR(D(), LIN(), LIN()).fit(external_predictions={"d": {"ml_l": np.zeros((len(S), 1)), "ml_m": np.full((len(S), 1), 0.4)}}).coef)
    probe("joint confidence bands, two treatments", lambda: dml.DoubleMLPLR(dml.DoubleMLData(C2, "y", ["d1", "d2"], X5), LIN(), LIN()).fit().bootstrap().confint(joint=True).shape)
    probe("quantile effects, QTE", lambda: dml.DoubleMLQTE(D(), RFC(), RFC(), quantiles=[0.5]).fit().coef)
    probe("GATE from IRM", lambda: dml.DoubleMLIRM(D(), LIN(), LOGIT()).fit().gate(pd.DataFrame({"a": S.x1 > 0, "b": S.x1 <= 0})).summary["coef"].tolist())
    probe("stacked learners through scikit-learn", lambda: dml.DoubleMLPLR(D(), __import__("sklearn.ensemble", fromlist=["x"]).StackingRegressor([("a", LIN()), ("b", RF())], final_estimator=LIN()), LIN()).fit().coef)
    probe("sensitivity benchmark", lambda: dml.DoubleMLPLR(D(), LIN(), LIN()).fit().sensitivity_benchmark(["x1"]).round(4).to_dict())
    probe("sensitivity analysis, IIVM", lambda: dml.DoubleMLIIVM(dml.DoubleMLData(PEN[["net_tfa", "p401", "e401", *XP]], "net_tfa", "p401", XP, "e401"), LIN(), LOGIT(), LOGIT(), subgroups={"always_takers": False, "never_takers": True}).fit().sensitivity_analysis())
if which == "econml":
    from econml.dml import LinearDML
    from econml.dr import LinearDRLearner
    from econml.iv.dml import OrthoIV
    T = S["d"].to_numpy()
    probe("two instruments, OrthoIV with projection", lambda: OrthoIV(model_y_xw=LIN(), model_t_xw=LIN(), model_t_xwz=LIN(), projection=True).fit(Y, T, Z=S[["z1", "z2"]].to_numpy(), W=X).intercept_)
    probe("three-arm treatment, LinearDRLearner", lambda: [LinearDRLearner(model_regression=LIN(), model_propensity=LOGIT()).fit(Y, S.arm.to_numpy(), W=X).intercept_(T=k) for k in (1, 2)])
    probe("clustered covariance option", lambda: __import__("econml.inference", fromlist=["x"]).StatsModelsInference(cov_type="cluster"))
    probe("repeated cross-fitting, mc_iters", lambda: LinearDML(model_y=LIN(), model_t=LIN(), mc_iters=5, mc_agg="median").fit(Y, T, W=X).intercept_)
    probe("sample weights", lambda: LinearDML(model_y=LIN(), model_t=LIN()).fit(Y, T, W=X, sample_weight=S.w.to_numpy()).intercept_)
    probe("effect varies with X", lambda: LinearDML(model_y=LIN(), model_t=LIN()).fit(Y, T, X=X[:, :1], W=X[:, 1:]).coef_)
if which == "causalis":
    from causalis.data_contracts import CausalData
    from causalis.scenarios.unconfoundedness import IRM
    C = C2.assign(t=(C2.d1 > 0).astype(int))
    mk = lambda **k: CausalData.from_df(C[["y", "t", "g", *X5]], treatment="t", outcome="y", confounders=X5, **k)
    probe("one-way clusters, IRM", lambda: IRM(mk(cluster="g"), ml_g=LIN(), ml_m=LOGIT()).fit().estimate().model_options.get("cov_type"))
    probe("repeated cross-fitting, n_rep=5", lambda: IRM(mk(), ml_g=LIN(), ml_m=LOGIT(), n_rep=5).fit().estimate().value)
    probe("sensitivity analysis", lambda: (lambda m: (m.estimate(), m.sensitivity_analysis(0.03, 0.03), m.sensitivity_summary)[2])(IRM(mk(), ml_g=LIN(), ml_m=LOGIT()).fit()))
if which == "causalml":
    from causalml.inference.meta import BaseDRRegressor, BaseRRegressor
    probe("user-supplied folds", lambda: BaseRRegressor(LIN(), n_fold=splits(S)).estimate_ate(X, S.d.to_numpy(), Y, p=np.full(len(S), 0.5)))
    probe("continuous treatment", lambda: BaseRRegressor(LIN()).estimate_ate(CLU[X5].to_numpy(), CLU.d1.to_numpy(), CLU.y.to_numpy()))
    probe("three-arm treatment", lambda: BaseDRRegressor(LIN()).estimate_ate(X, S.arm.to_numpy(), Y)[0])
