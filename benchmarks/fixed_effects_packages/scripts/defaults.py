"""What a plain call reports, and which options bring the packages together.

castle doctrine, l_homicide on post, state and year effects. Usage: python -I defaults.py DATADIR
"""
import sys
import tempfile
import warnings

warnings.simplefilter("ignore")
import fereg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import pyfixest as pf  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from fasthdfe import ppmlhdfe, reghdfe  # noqa: E402
from hdfe_stream import feols_stream  # noqa: E402
from linearmodels.iv import AbsorbingLS  # noqa: E402
from linearmodels.panel import PanelOLS  # noqa: E402

import statspai as sp  # noqa: E402

c = pd.read_csv(f"{sys.argv[1]}/castle.csv")
q, d = pl.from_pandas(c), c.set_index(["sid", "year"])
F = "l_homicide ~ post | sid + year"
R = "l_homicide ~ post | sid + region^year"
wd = dict(workdir=tempfile.mkdtemp(), verbose=False)
OLS = "l_homicide ~ post + C(sid) + C(year)"


def line(block, name, se, p=float("nan")):
    print(f"{block}|{name}|{float(se):.8f}|{float(p):.6f}")


def hs(f, **k):
    t = feols_stream(f, q, **wd, **k).tidy()
    return t["Std. Error"][0], t["Pr(>|t|)"][0]


def fx(r):
    return r.se()["post"], r.pvalue()["post"]


def sr(r):
    return r.std_errors["post"], r.pvalues["post"]


def fh(r):
    return np.ravel(r.bse)[0], np.ravel(r.pvalues)[0]


absorb = c[["sid", "year"]].astype("category")
A = AbsorbingLS(c["l_homicide"], c[["post"]], absorb=absorb)
P2 = PanelOLS(d["l_homicide"], d[["post"]], entity_effects=True, time_effects=True)

print("block|run|SE|p-value")
b = "1 plain call"
line(b, "sp.feols", *sr(sp.feols(F, c)))
line(b, "pyfixest.feols", *fx(pf.feols(F, c)))
line(b, "fereg.feols", *fx(fereg.feols(F, c)))
line(b, "hdfe_stream.feols_stream", *hs(F))
line(b, "PanelOLS.fit()", *sr(P2.fit()))
line(b, "AbsorbingLS.fit()", *sr(A.fit()))
line(b, "smf.ols with C()", (r := smf.ols(OLS, c).fit()).bse["post"], r.pvalues["post"])
r = reghdfe(["l_homicide"], ["post"], ["sid", "year"], c, print_stata_style_summary=False)
print(f"{b}|fasthdfe.reghdfe|{'has SE' if hasattr(r, 'bse') else 'no SE'}|setype default is 'none'")

b = "2 clustered by state"
cl = {"CRV1": "sid"}
line(b, "sp.feols", *sr(sp.feols(F, c, vcov=cl)))
line(b, "pyfixest.feols", *fx(pf.feols(F, c, vcov=cl)))
line(b, "fereg.feols", *fx(fereg.feols(F, c, vcov=cl)))
line(b, "hdfe_stream", *hs(F, vcov=cl))
line(b, "fasthdfe.reghdfe", *fh(reghdfe(["l_homicide"], ["post"], ["sid", "year"], c, setype="cluster", clustvars=["sid"], print_stata_style_summary=False)))
line(b, "PanelOLS", *sr(P2.fit(cov_type="clustered", cluster_entity=True)))
line(b, "PanelOLS group_debias=True", *sr(P2.fit(cov_type="clustered", cluster_entity=True, group_debias=True)))
line(b, "AbsorbingLS", *sr(A.fit(cov_type="clustered", clusters=c["sid"])))
line(b, "AbsorbingLS debiased=True", *sr(A.fit(cov_type="clustered", clusters=c["sid"], debiased=True)))
line(b, "smf.ols with C()", (r := smf.ols(OLS, c).fit(cov_type="cluster", cov_kwds={"groups": c["sid"]})).bse["post"], r.pvalues["post"])
line(b, "smf.ols with C(), use_t=True", (r := smf.ols(OLS, c).fit(cov_type="cluster", cov_kwds={"groups": c["sid"]}, use_t=True)).bse["post"], r.pvalues["post"])
line(b, "sp.feols, ssc counts all FE (areg)", *sr(sp.feols(F, c, vcov=cl, ssc=sp.ssc("areg"))))
line(b, "pyfixest, ssc(k_fixef='full')", *fx(pf.feols(F, c, vcov=cl, ssc=pf.ssc(k_fixef="full"))))
line(b, "fereg, ssc(k_fixef='full')", *fx(fereg.feols(F, c, vcov=cl, ssc=fereg.ssc(k_fixef="full"))))

b = "3 state + region^year, iid: redundant effects"
line(b, "sp.feols", *sr(sp.feols(R, c)))
line(b, "pyfixest.feols", *fx(pf.feols(R.replace("^", ":"), c)))
line(b, "fereg.feols", *fx(fereg.feols(R, c)))
line(b, "sp.hdfe_ols", *sr(sp.hdfe_ols(R, c)))
line(b, "hdfe_stream, fe_dof='exact' (default)", *hs(R))
line(b, "hdfe_stream, fe_dof='pyfixest'", *hs(R, fe_dof="pyfixest"))
c["ry"] = c["region"].astype(str) + "_" + c["year"].astype(str)
line(b, "smf.ols, dummies", smf.ols("l_homicide ~ post + C(sid) + C(ry)", c).fit().bse["post"])

b = "4 Poisson, clustered by state"
G = "homicide ~ post | sid + year"
line(b, "sp.fepois", *sr(sp.fepois(G, data=c, vcov=cl)))
line(b, "pyfixest.fepois", *fx(pf.fepois(G, c, vcov=cl)))
line(b, "sp.ppmlhdfe", *sr(sp.ppmlhdfe(G, c, cluster="sid")))
line(b, "fasthdfe.ppmlhdfe", *fh(ppmlhdfe(["homicide"], ["post"], ["sid", "year"], c, setype="cluster", clustvars=["sid"], print_stata_style_summary=False)))
line(b, "pyfixest, ssc(k_adj=False)", *fx(pf.fepois(G, c, vcov=cl, ssc=pf.ssc(k_adj=False))))
