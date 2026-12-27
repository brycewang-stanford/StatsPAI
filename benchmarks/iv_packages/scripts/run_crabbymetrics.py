import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import crabbymetrics as cm
version("crabbymetrics", "numpy")
y = CARD["lwage"].to_numpy(float); D = CARD[["educ"]].to_numpy(float); C = CARD[XS].to_numpy(float)
for case, zs in CASES.items():
    m = cm.TwoSLS(); m.fit(D, C, CARD[zs].to_numpy(float), y)
    s = m.summary(); out(case, "b", s["coef"][0]); out(case, "se_default", s["coef_se"][0])
    out(case, "se_iid", m.summary(vcov="vanilla")["coef_se"][0]); out(case, "se_hc1", m.summary(vcov="hc1")["coef_se"][0])
    out(case, "ar_rob_F", m.anderson_rubin_test()["statistic"])
