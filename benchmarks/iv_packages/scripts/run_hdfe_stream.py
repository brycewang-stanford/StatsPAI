import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import tempfile, polars as pl
from hdfe_stream import feols_stream
version("hdfe-stream", "polars", "numpy", "scipy")
wd = tempfile.mkdtemp()
kw = dict(workdir=wd, verbose=False)
se = lambda m, v: float(m.tidy().filter(pl.col("Coefficient") == v)["Std. Error"][0])
b = lambda m, v: float(m.tidy().filter(pl.col("Coefficient") == v)["Estimate"][0])

card, adh = pl.from_pandas(CARD), pl.from_pandas(ADH)
for case, zs in CASES.items():
    f = f"lwage ~ {X} | educ ~ {' + '.join(zs)}"
    iid, hc1 = feols_stream(f, card, vcov="iid", **kw), feols_stream(f, card, vcov="hetero", **kw)
    out(case, "b", b(iid, "educ")); out(case, "se_iid", se(iid, "educ")); out(case, "se_hc1", se(hc1, "educ"))
    out(case, "se_default", se(feols_stream(f, card, **kw), "educ"))
    out(case, "F_iid", iid.f_stat_1st_stage); out(case, "F_hc1", hc1.f_stat_1st_stage)
    dg = hc1.iv_diag; out(case, "Feff", dg["effective_f"]["F"])
    if case == "over":
        out(case, "sargan", iid.iv_diag["overid"]["statistic"]); out(case, "hansenJ", dg["overid"]["statistic"])
    out(case, "endog_C_iid", iid.iv_diag["endogeneity"]["statistic"])
    print("NOTE", case, "AR iid", iid.iv_diag["anderson_rubin"]); print("NOTE", case, "AR hetero", dg["anderson_rubin"])

for case, w in (("adh_w", W2), ("adh_u", None)):
    m = feols_stream(f"{Y2} ~ {X2} | division + yr | {D2} ~ {Z2}", adh, vcov={"CRV1": "statefip"}, weights=w, **kw)
    out(case, "b", b(m, D2)); out(case, "se_cl", se(m, D2)); out(case, "F_cl", m.f_stat_1st_stage); out(case, "Feff", m.iv_diag["effective_f"]["F"])
    print("NOTE", case, "AR", m.iv_diag["anderson_rubin"])
