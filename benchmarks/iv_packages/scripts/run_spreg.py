import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import spreg
version("spreg", "numpy", "scipy")
y = CARD[["lwage"]].to_numpy(float); D = CARD[["educ"]].to_numpy(float); C = CARD[XS].to_numpy(float)
for case, zs in CASES.items():
    Z = CARD[zs].to_numpy(float)
    f = lambda **k: spreg.TSLS(y, C, D, Z, **k)
    out(case, "b", f().betas[-1]); out(case, "se_default", f().std_err[-1])
    out(case, "se_iid_n", f().std_err[-1]); out(case, "se_iid", f(sig2n_k=True).std_err[-1])
    out(case, "se_hc0", f(robust="white").std_err[-1]); out(case, "se_hc1", f(robust="white", sig2n_k=True).std_err[-1])
    out(case, "wu", f().dwh[0])
