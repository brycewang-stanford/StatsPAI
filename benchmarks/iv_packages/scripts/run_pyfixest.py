import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import pyfixest as pf
version("pyfixest", "numpy", "scipy", "pandas")

for case, zs in CASES.items():
    f = f"lwage ~ {X} + [educ ~ {' + '.join(zs)}]"
    iid, hc1 = pf.feols(f, CARD, vcov="iid"), pf.feols(f, CARD, vcov="hetero")
    out(case, "b", iid.coef()["educ"]); out(case, "se_iid", iid.se()["educ"]); out(case, "se_hc1", hc1.se()["educ"])
    out(case, "se_default", pf.feols(f, CARD).se()["educ"])
    for m in (iid, hc1):
        m.IV_Diag()
    out(case, "F_iid", iid.first_stage.diagnostics.f_stat); out(case, "F_hc1", hc1.first_stage.diagnostics.f_stat)
    out(case, "Feff", hc1.first_stage.diagnostics.effective_f if hasattr(hc1.first_stage.diagnostics, "effective_f") else hc1.first_stage.diagnostics.eff_f)

# Effective F again, with the controls partialled out by hand first (Frisch-Waugh). It should not move by more than
# the degrees-of-freedom factor (n - 8) / (n - 3) = 0.9983.
W = np.column_stack([np.ones(len(CARD)), CARD[XS]])
res = lambda v: v - W @ np.linalg.lstsq(W, v, rcond=None)[0]
q = pd.DataFrame({c: res(CARD[c].to_numpy(float)) for c in ("lwage", "educ", "nearc2", "nearc4")})
m = pf.feols("lwage ~ 1 + [educ ~ nearc2 + nearc4]", q, vcov="hetero"); m.IV_Diag()
out("over", "Feff_partialled", m.first_stage.diagnostics.eff_f)
# The definition, computed directly: pi' Q pi / tr(V Q), Q = Z'MZ, V = HC1 covariance of pi
Z = q[["nearc2", "nearc4"]].to_numpy(); d = q["educ"].to_numpy(); Q = Z.T @ Z; pi = np.linalg.solve(Q, Z.T @ d); e = d - Z @ pi
n, k = len(d), W.shape[1] + 2; V = np.linalg.inv(Q) @ ((Z * e[:, None]).T @ (Z * e[:, None])) @ np.linalg.inv(Q) * n / (n - k)
out("over", "Feff_by_hand", pi @ Q @ pi / np.trace(V @ Q))

for case, w in (("adh_w", W2), ("adh_u", None)):
    m = pf.feols(f"{Y2} ~ {X2} + [{D2} ~ {Z2}] | division + yr", ADH, vcov={"CRV1": "statefip"}, weights=w); m.IV_Diag()
    out(case, "b", m.coef()[D2]); out(case, "se_cl", m.se()[D2])
    out(case, "F_cl", m.first_stage.diagnostics.f_stat); out(case, "Feff", m.first_stage.diagnostics.eff_f)
