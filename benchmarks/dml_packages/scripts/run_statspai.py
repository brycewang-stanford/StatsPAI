"""StatsPAI on the shared folds and learners."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import statspai as sp
print("VERSION statspai", sp.__version__); version("numpy", "scikit-learn")
r = lambda m: (m.estimate, m.se)

for case, (df, y, d, x) in CASES.items():
    kw = dict(data=df, y=y, treat=d, covariates=x, fold_indices=df["fold"].to_numpy())
    attempt(case, "plr_linear", lambda: r(sp.dml(**kw, model="plr", ml_g=LIN(), ml_m=LIN())))
    attempt(case, "plr_logit", lambda: r(sp.dml(**kw, model="plr", ml_g=LIN(), ml_m=LOGIT())))
    attempt(case, "plr_rf", lambda: r(sp.dml(**kw, model="plr", ml_g=RF(), ml_m=RFC())))
    attempt(case, "irm_ate_linear", lambda: r(sp.dml(**kw, model="irm", ml_g=LIN(), ml_m=LOGIT())))
    attempt(case, "irm_att_linear", lambda: r(sp.dml(**kw, model="irm", ml_g=LIN(), ml_m=LOGIT(), score="ATTE")))
    attempt(case, "irm_ate_linear_normalized", lambda: r(sp.dml(**kw, model="irm", ml_g=LIN(), ml_m=LOGIT(), normalize_ipw=True)))
    attempt(case, "irm_ate_rf", lambda: r(sp.dml(**kw, model="irm", ml_g=RF(), ml_m=RFC())))
    attempt(case, "irm_att_rf", lambda: r(sp.dml(**kw, model="irm", ml_g=RF(), ml_m=RFC(), score="ATTE")))

# 401(k) participation, instrumented by eligibility
kw = dict(data=PEN, y="net_tfa", treat="p401", covariates=XP, instrument="e401", fold_indices=PEN["fold"].to_numpy())
attempt("pension", "pliv_linear", lambda: r(sp.dml(**kw, model="pliv", ml_g=LIN(), ml_m=LIN(), ml_r=LIN())))
attempt("pension", "iivm_linear", lambda: r(sp.dml(**kw, model="iivm", ml_g=LIN(), ml_m=LOGIT(), ml_r=LOGIT())))
attempt("pension", "iivm_rf", lambda: r(sp.dml(**kw, model="iivm", ml_g=RF(), ml_m=RFC(), ml_r=RFC())))
kw["fold_indices"] = PEN["fold_zd"].to_numpy()
attempt("pension", "iivm_linear_folds_zd", lambda: r(sp.dml(**kw, model="iivm", ml_g=LIN(), ml_m=LOGIT(), ml_r=LOGIT())))

# clusters and two treatments
kw = dict(data=CLU, y="y", covariates=X5, model="plr", ml_g=LIN(), ml_m=LIN(), fold_indices=CLU["fold"].to_numpy())
attempt("cluster", "plr_iid", lambda: r(sp.dml(**kw, treat="d1")))
attempt("cluster", "plr_clustered", lambda: r(sp.dml(**kw, treat="d1", cluster="g")))
try:
    two = sp.dml(**kw, treat=["d1", "d2"])
    for k in ("d1", "d2"): out("cluster", f"two_treatments_{k}", two.params[k], two.std_errors[k])
except Exception as e:
    print("ERROR cluster two_treatments", type(e).__name__, e)

# two-period DiD
kw = dict(data=DID, y="dy", treat="d", covariates=X4, ml_g=LIN(), ml_m=LOGIT(), fold_indices=DID["fold"].to_numpy())
attempt("did", "att_linear", lambda: r(sp.dml_did(**kw)))
attempt("did", "att_linear_not_normalized", lambda: r(sp.dml_did(**kw, in_sample_normalization=False)))

# sensitivity to an omitted confounder, 401(k), 3% and 3%
for model, lm in (("plr", LIN()), ("irm", LOGIT())):
    m = sp.dml(data=PEN, y="net_tfa", treat="e401", covariates=XP, fold_indices=PEN["fold"].to_numpy(), model=model, ml_g=LIN(), ml_m=lm)
    s = sp.dml_sensitivity(m, cf_y=0.03, cf_d=0.03)
    out("pension", f"sens_{model}_bounds", s.adjusted_estimate_low, s.adjusted_estimate_high)
    out("pension", f"sens_{model}_ci", s.ci_low, s.ci_high); out("pension", f"sens_{model}_rv", s.rv_q, s.rv_qa)
