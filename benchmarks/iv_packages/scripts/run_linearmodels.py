import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
from linearmodels.iv import IV2SLS, IVLIML
version("linearmodels", "numpy", "scipy", "pandas")

for case, zs in CASES.items():
    f = f"lwage ~ 1 + {X} + [educ ~ {' + '.join(zs)}]"
    m = IV2SLS.from_formula(f, CARD)
    fit = {(c, d): m.fit(cov_type=c, debiased=d) for c in ("unadjusted", "robust") for d in (True, False)}
    out(case, "b", fit["unadjusted", True].params["educ"])
    for k, a in (("se_iid", ("unadjusted", True)), ("se_iid_n", ("unadjusted", False)), ("se_hc0", ("robust", False)), ("se_hc1", ("robust", True))):
        out(case, k, fit[a].std_errors["educ"])
    out(case, "se_default", m.fit().std_errors["educ"])
    fs = fit["unadjusted", True].first_stage
    out(case, "F_iid", fs.diagnostics.loc["educ", "f.stat"])
    r = fit["robust", True].first_stage
    print("NOTE", case, "robust debiased f.stat", r.diagnostics.loc["educ", "f.stat"], r.diagnostics.loc["educ", "f.dist"])
    out(case, "F_hc1", r.kleibergen_paap_f)
    out(case, "wu", fit["unadjusted", True].wu_hausman().stat)
    if case == "over":
        out(case, "sargan", fit["unadjusted", True].sargan.stat); out(case, "hansenJ", fit["unadjusted", True].wooldridge_overid.stat)
    li = IVLIML.from_formula(f, CARD).fit(cov_type="unadjusted", debiased=True)
    out(case, "liml_b", li.params["educ"]); out(case, "liml_se_iid", li.std_errors["educ"])

for case, w in (("adh_w", ADH[W2]), ("adh_u", None)):
    m = IV2SLS.from_formula(f"{Y2} ~ 1 + {X2} + C(division) + C(yr) + [{D2} ~ {Z2}]", ADH, weights=w)
    r = m.fit(cov_type="clustered", clusters=ADH.statefip, debiased=True)
    out(case, "b", r.params[D2]); out(case, "se_cl", r.std_errors[D2])
    out(case, "se_cl_default", m.fit(cov_type="clustered", clusters=ADH.statefip).std_errors[D2])
    out(case, "F_cl", r.first_stage.kleibergen_paap_f); out(case, "wu", r.wu_hausman().stat)
