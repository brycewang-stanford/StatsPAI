import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
from statsmodels.sandbox.regression.gmm import IV2SLS, IVGMM
version("statsmodels", "numpy", "scipy")
CARD["one"] = 1.0
y = CARD["lwage"].to_numpy(); X_ = CARD[["one"] + XS + ["educ"]].to_numpy(float)
for case, zs in CASES.items():
    Z = CARD[["one"] + XS + zs].to_numpy(float)
    m = IV2SLS(y, X_, Z).fit()
    out(case, "b", m.params[-1]); out(case, "se_iid", m.bse[-1]); out(case, "se_default", m.bse[-1])
    out(case, "hausman_chi2", m.spec_hausman()[0])
    attempt(case, "se_hc1", lambda: m.HC1_se[-1])
    attempt(case, "se_hc1", lambda: m.get_robustcov_results("HC1").bse[-1])
    if case == "over":       # the over-identification test lives on the GMM class (two-step GMM, not 2SLS)
        g = IVGMM(y, X_, Z).fit(optim_args={"disp": 0}); out(case, "gmm2_b", g.params[-1]); out(case, "gmm2_J", g.jtest()[0])
D_ = pd.get_dummies(ADH[["division", "yr"]].astype(str), drop_first=True, dtype=float).to_numpy()
C_ = np.column_stack([np.ones(len(ADH)), ADH[X2], D_])
m = IV2SLS(ADH[Y2].to_numpy(), np.column_stack([C_, ADH[D2]]), np.column_stack([C_, ADH[Z2]])).fit()
out("adh_u", "b", m.params[-1])     # iid standard errors only: no clustering, no weights
attempt("adh_u", "se_cl", lambda: m.get_robustcov_results("cluster", groups=ADH.statefip.to_numpy()).bse[-1])
# That number is not the clustered 2SLS standard error. Two versions of the sandwich, by hand: scores built from the
# projected regressors Xhat (2SLS) and scores built from the raw regressors X.
Xr = np.column_stack([C_, ADH[D2]]); Zr = np.column_stack([C_, ADH[Z2]]); Xh = Zr @ np.linalg.lstsq(Zr, Xr, rcond=None)[0]
e = ADH[Y2].to_numpy() - Xr @ m.params; N, K = Xr.shape; G = ADH.statefip.nunique(); B = np.linalg.inv(Xh.T @ Xh)
for name, S in (("projected", Xh), ("raw", Xr)):
    s = pd.DataFrame(S * e[:, None]).groupby(ADH.statefip).sum().to_numpy()
    out("adh_u", f"se_cl_hand_{name}_scores", np.sqrt((B @ s.T @ s @ B)[-1, -1] * G / (G - 1) * (N - 1) / (N - K)))
