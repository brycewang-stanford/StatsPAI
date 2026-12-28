import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import statspai as sp
version("statspai", "statspai-hdfe", "numpy", "scipy", "pandas")

for case, zs in CASES.items():
    f = f"lwage ~ (educ ~ {' + '.join(zs)}) + {X}"
    iid, hc0, hc1 = (sp.ivreg(f, data=CARD, robust=r) for r in ("nonrobust", "hc0", "hc1"))
    big = sp.ivreg(f, data=CARD, small=False)
    out(case, "b", iid.params["educ"])
    for k, m in (("se_iid", iid), ("se_iid_n", big), ("se_hc0", hc0), ("se_hc1", hc1), ("se_default", iid)):
        out(case, k, m.std_errors["educ"])
    out(case, "F_iid", iid.diagnostics["First-stage F (educ)"])
    out(case, "F_hc1", hc1.diagnostics["First-stage F (educ)"])
    out(case, "Feff", hc1.diagnostics["Olea-Pflueger effective F"])
    out(case, "wu", iid.diagnostics["Hausman F-stat"])
    if case == "over":
        out(case, "sargan", hc1.diagnostics["Sargan chi2 (i.i.d.)"]); out(case, "hansenJ", hc1.diagnostics["Hansen J statistic"])
    li = sp.liml(f, data=CARD); out(case, "liml_b", li.params["educ"]); out(case, "liml_se_iid", li.std_errors["educ"])
    kw = dict(data=CARD, y="lwage", endog="educ", instruments=zs, exog=XS)
    ar = sp.anderson_rubin_test(**kw); out(case, "ar_F", ar["ar_stat"]); out(case, "ar_ci", ar["ar_ci"])
    out(case, "ar_rob_ci", sp.anderson_rubin_test(**kw, ar_vcov="HC1")["ar_ci"])
    wr = sp.weakrobust(**kw); out(case, "clr_ci", wr["clr_ci"])
    out(case, "k_ci_default_call", wr["k_ci"]); print("NOTE", case, "k_is_unbounded", wr["k_is_unbounded"])
    print("NOTE", case, "k_set default call", wr["k_set"])
    print("NOTE", case, "k_set test_vcov='classic'", sp.weakrobust(**kw, test_vcov="classic")["k_set"])

g = f"{Y2} ~ ({D2} ~ {Z2}) + {X2}"
for case, w in (("adh_w", W2), ("adh_u", None)):
    m = sp.ivreg(g, data=ADH, absorb=["division", "yr"], cluster="statefip", weights=w)
    out(case, "b", m.params[D2]); out(case, "se_cl", m.std_errors[D2])
    out(case, "F_cl", m.diagnostics["KP rk Wald F"]); out(case, "Feff", m.diagnostics["Olea-Pflueger effective F"])
    out(case, "F_cl_first_stage_row", m.diagnostics[f"First-stage F ({D2})"])
    out(case, "F_iid_first_stage_row", m.diagnostics[f"First-stage F, non-robust ({D2})"])
    out(case, "wu", m.diagnostics["Hausman F-stat"])
    d = sp.ivreg(g + " + C(division) + C(yr)", data=ADH, cluster="statefip", weights=w)      # same model, dummies
    out(case, "b_dummies", d.params[D2]); out(case, "se_cl_dummies", d.std_errors[D2])
    out(case, "F_cl_dummies", d.diagnostics[f"First-stage F ({D2})"])
    out(case, "F_iid_dummies", d.diagnostics[f"First-stage F, non-robust ({D2})"])
    out(case, "wu_dummies", d.diagnostics["Hausman F-stat"])
    h = sp.feols(f"{Y2} ~ {X2} | division + yr | {D2} ~ {Z2}", data=ADH, vcov={"CRV1": "statefip"}, weights=w)
    out(case, "b_feols", h.params[D2]); out(case, "se_cl_feols", h.std_errors[D2])
iv = sp.iv_diag(ADH, y=Y2, endog=D2, instruments=Z2, exog=X2, absorb=["division", "yr"], cluster="statefip", n_boot=0)
print("NOTE adh_u iv_diag\n" + iv.summary())
