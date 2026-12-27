import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
# Run twice by run_all.sh: with the newest NumPy and with NumPy 2.3.5 (see RESULTS.md).
from ivmodels import KClass
import ivmodels.tests as T
version("ivmodels", "numpy", "scipy")
y = CARD["lwage"].to_numpy(float); D = CARD[["educ"]].to_numpy(float); C = CARD[XS].to_numpy(float); n, mc = len(y), len(XS) + 1
for case, zs in CASES.items():
    Z = CARD[zs].to_numpy(float)
    b = KClass("tsls").fit(D, y, Z=Z, C=C).coef_[0]; li = KClass("liml").fit(D, y, Z=Z, C=C)
    out(case, "b", b); out(case, "liml_b", li.coef_[0])
    for est, k in (("tsls", "se_iid"), ("liml", "liml_se_iid")):          # no SE attribute: backed out of the Wald test
        out(case, k + "_from_wald", abs((b if est == "tsls" else li.coef_[0])) / np.sqrt(T.wald_test(Z, D, y, np.array([0.0]), C=C, estimator=est)[0]))
    out(case, "F_iid", T.rank_test(Z, D, C=C)[0] / len(zs))
    for cv in ("chi2", "f"):
        q = T.inverse_anderson_rubin_test(Z, D, y, C=C, critical_values=cv); print("NOTE", case, "AR", cv, q)
        lo_hi = [complex(v.strip(" ()")).real for v in str(q).strip("[]").split(",")]      # one bounded interval on these data
        out(case, "ar_ci" if cv == "f" else "ar_ci_chi2", lo_hi)
    out(case, "ar_F", T.anderson_rubin_test(Z, D, y, np.array([0.0]), C=C)[0])
    for name in ("conditional_likelihood_ratio", "lagrange_multiplier"):
        try:
            print("NOTE", case, name, getattr(T, f"inverse_{name}_test")(Z, D, y, C=C))
        except Exception as e:
            print("ERROR", case, name, type(e).__name__, str(e)[:200])
    if case == "over":
        out(case, "J_tsls", T.j_test(Z, D, y, C=C, estimator="tsls")[0]); out(case, "J_liml", T.j_test(Z, D, y, C=C)[0])
