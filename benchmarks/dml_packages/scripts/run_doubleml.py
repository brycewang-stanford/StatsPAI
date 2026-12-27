"""DoubleML (Python) on the shared folds and learners."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import doubleml as dml
version("doubleml", "numpy", "scikit-learn")

def go(m, df, folds="fold"):
    m.set_sample_splitting([splits(df, folds)]); m.fit(); return m
r = lambda m: (m.coef[0], m.se[0])
def data(df, y, d, x, z=None, **k): return dml.DoubleMLData(df[[*dict.fromkeys([y, *([d] if isinstance(d, str) else d), *x, *([z] if z else []), *k.get("cluster_cols", [])])]], y, d, x, z, **k)

for case, (df, y, d, x) in CASES.items():
    D = data(df, y, d, x)
    attempt(case, "plr_linear", lambda: r(go(dml.DoubleMLPLR(D, LIN(), LIN()), df)))
    attempt(case, "plr_logit", lambda: r(go(dml.DoubleMLPLR(D, LIN(), LOGIT()), df)))
    attempt(case, "plr_rf", lambda: r(go(dml.DoubleMLPLR(D, RF(), RFC()), df)))
    attempt(case, "irm_ate_linear", lambda: r(go(dml.DoubleMLIRM(D, LIN(), LOGIT()), df)))
    attempt(case, "irm_att_linear", lambda: r(go(dml.DoubleMLIRM(D, LIN(), LOGIT(), score="ATTE"), df)))
    attempt(case, "irm_ate_linear_normalized", lambda: r(go(dml.DoubleMLIRM(D, LIN(), LOGIT(), normalize_ipw=True), df)))
    attempt(case, "irm_ate_rf", lambda: r(go(dml.DoubleMLIRM(D, RF(), RFC()), df)))
    attempt(case, "irm_att_rf", lambda: r(go(dml.DoubleMLIRM(D, RF(), RFC(), score="ATTE"), df)))

D = data(PEN, "net_tfa", "p401", XP, "e401"); sub = {"always_takers": False, "never_takers": True}
attempt("pension", "pliv_linear", lambda: r(go(dml.DoubleMLPLIV(D, LIN(), LIN(), LIN()), PEN)))
attempt("pension", "iivm_linear", lambda: r(go(dml.DoubleMLIIVM(D, LIN(), LOGIT(), LOGIT(), subgroups=sub), PEN)))
attempt("pension", "iivm_linear_folds_zd", lambda: r(go(dml.DoubleMLIIVM(D, LIN(), LOGIT(), LOGIT(), subgroups=sub), PEN, "fold_zd")))
attempt("pension", "iivm_linear_default_subgroups", lambda: r(go(dml.DoubleMLIIVM(D, LIN(), LOGIT(), LOGIT()), PEN)))
attempt("pension", "iivm_rf", lambda: r(go(dml.DoubleMLIIVM(D, RF(), RFC(), RFC(), subgroups=sub), PEN)))

attempt("cluster", "plr_iid", lambda: r(go(dml.DoubleMLPLR(data(CLU, "y", "d1", X5), LIN(), LIN()), CLU)))
def clustered():
    m = dml.DoubleMLPLR(data(CLU, "y", "d1", X5, cluster_cols=["g"]), LIN(), LIN(), n_folds=5)
    G = CLU.drop_duplicates("g").sort_values("g"); f, codes = G["fold"].to_numpy(), G["g"].to_numpy()
    m.set_sample_splitting([splits(CLU)], [[[[codes[f != k]], [codes[f == k]]] for k in range(5)]]); m.fit(); return r(m)
attempt("cluster", "plr_clustered", clustered)
two = go(dml.DoubleMLPLR(data(CLU, "y", ["d1", "d2"], X5), LIN(), LIN()), CLU)
for i, k in enumerate(("d1", "d2")): out("cluster", f"two_treatments_{k}", two.coef[i], two.se[i])

W = DID.assign(id=range(len(DID)))
attempt("did", "att_linear", lambda: r(go(dml.DoubleMLDID(dml.DoubleMLDIDData(DID[["dy", "d", *X4]], "dy", "d", X4), LIN(), LOGIT()), DID)))
attempt("did", "att_linear_not_normalized", lambda: r(go(dml.DoubleMLDID(dml.DoubleMLDIDData(DID[["dy", "d", *X4]], "dy", "d", X4), LIN(), LOGIT(), in_sample_normalization=False), DID)))

for model, m in (("plr", dml.DoubleMLPLR(data(PEN, "net_tfa", "e401", XP), LIN(), LIN())), ("irm", dml.DoubleMLIRM(data(PEN, "net_tfa", "e401", XP), LIN(), LOGIT()))):
    s = go(m, PEN).sensitivity_analysis(cf_y=0.03, cf_d=0.03, rho=1.0).sensitivity_params
    out("pension", f"sens_{model}_bounds", s["theta"]["lower"][0], s["theta"]["upper"][0])
    out("pension", f"sens_{model}_ci", s["ci"]["lower"][0], s["ci"]["upper"][0]); out("pension", f"sens_{model}_rv", s["rv"][0], s["rva"][0])
