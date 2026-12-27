"""Ask each package for each feature and record what happens. Usage: python -I features.py DATADIR

ok = the call returned a result with this installation; NO = it raised (message printed).
A NO can mean "missing extra": the message says so.
"""
import contextlib
import io
import sys
import tempfile
import warnings

warnings.simplefilter("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

D = sys.argv[1]
c = pd.read_csv(f"{D}/castle.csv")
j = pd.read_csv(f"{D}/jobs.csv")
c["l2"] = 2 * c["l_homicide"] + np.sin(np.arange(len(c)))
c["lat"], c["lon"] = 30 + c["sid"] % 7, -90 + c["sid"] % 11
j["pos"] = (j["count"] > 0).astype(int)
j["half"] = (j["industry"] > 4).astype(int)
j["off"] = 0.1 * j["x2"]


def show(pkg, name, f):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = f()
    except Exception as exc:
        print(f"{pkg}|{name}|NO|{type(exc).__name__}: {' '.join(str(exc).split())[:200]}")
        return
    txt = type(r).__name__
    try:
        eng = getattr(r[0] if isinstance(r, list) else r, "model_info", {}).get("backend")
        if eng:
            txt += f" (engine {eng})"
    except Exception:
        pass
    try:
        se = r.std_errors if hasattr(r, "std_errors") else r.se() if callable(getattr(r, "se", None)) else None
        if se is not None:
            txt += f", first SE {float(np.ravel(se)[0]):.8f}"
    except Exception:
        pass
    print(f"{pkg}|{name}|ok|{txt}", flush=True)


F2 = "l_homicide ~ post | sid + year"
HAC = {"time_id": "year", "panel_id": "sid", "lag": 2}
CON = {"lat": "lat", "lon": "lon", "cutoff": "300km"}


def common(pkg, feols, fepois, feglm, C=lambda d: d, colon="^"):
    show(pkg, "two-way FE, default SE", lambda: feols(F2, C(c)))
    show(pkg, "interacted FE", lambda: feols(f"l_homicide ~ post | sid + region{colon}year", C(c)))
    show(pkg, "varying slopes", lambda: feols("l_homicide ~ post | sid[year] + year", C(c)))
    show(pkg, "csw0() in FE", lambda: feols("l_homicide ~ post | csw0(sid, year)", C(c)))
    show(pkg, "several outcomes", lambda: feols("l_homicide + l2 ~ post | sid + year", C(c)))
    show(pkg, "split sample", lambda: feols("y ~ x1 | worker + year", C(j), split="half"))
    show(pkg, "i() with reference", lambda: feols("l_homicide ~ i(year, post, ref=2000) | sid + year", C(c)))
    show(pkg, "CRV3 one-way, FE not nested", lambda: feols(F2, C(c), vcov={"CRV3": "sid"}))
    show(pkg, "HC3 with FE", lambda: feols(F2, C(c), vcov="HC3"))
    show(pkg, "logit with FE", lambda: feglm("pos ~ x1 + x2 | worker + year", C(j), family="logit"))
    show(pkg, "probit with FE", lambda: feglm("pos ~ x1 + x2 | worker + year", C(j), family="probit"))
    show(pkg, "Poisson with offset", lambda: fepois("count ~ x1 | worker + year", C(j), offset="off"))


import statspai as sp  # noqa: E402

P = "StatsPAI"
common(P, lambda f, d, **k: sp.feols(f, data=d, **k), lambda f, d, **k: sp.fepois(f, data=d, **k),
       lambda f, d, **k: sp.feglm(f, data=d, **k))
show(P, "interacted FE, sp.hdfe_ols", lambda: sp.hdfe_ols("l_homicide ~ post | sid + region^year", c))
show(P, "CR2 with FE", lambda: sp.feols(F2, c, vce="CR2", cluster="sid"))
show(P, "CR3 with FE", lambda: sp.feols(F2, c, vce="CR3", cluster="sid"))
show(P, "logit bias correction", lambda: sp.feglm("pos ~ x1 + x2 | worker + year", data=j, family="logit", bias_correction=True))
show(P, "Gelbach decomposition function", lambda: sp.gelbach)
show(P, "Driscoll-Kraay", lambda: sp.feols(F2, c, vcov="DK", vcov_kwargs=HAC))
show(P, "Conley", lambda: sp.feols(F2, c, vce="conley", conley_lat="lat", conley_lon="lon", conley_cutoff=300))
show(P, "wild cluster bootstrap", lambda: sp.feols(F2, c, vce="wild", cluster="sid", seed=1))
show(P, "regression table", lambda: sp.regtable([sp.feols(F2, c)]))
show(P, "fixed-effect values", lambda: sp.feols(F2, c).fixef())
show(P, "polars input", lambda: sp.feols(F2, pl.from_pandas(c)))

import fereg  # noqa: E402
import pyfixest as pf  # noqa: E402

for P, m in (("pyfixest", pf), ("fereg", fereg)):
    common(P, m.feols, m.fepois, m.feglm, colon=":" if P == "pyfixest" else "^")
    show(P, "CR2 with FE", lambda: m.feols(F2, c, vcov={"CRV2": "sid"}))
    show(P, "Driscoll-Kraay", lambda: m.feols(F2, c, vcov="DK", vcov_kwargs=HAC))
    show(P, "Conley", lambda: m.feols(F2, c, vcov="conley", vcov_kwargs=CON))
    show(P, "wild cluster bootstrap", lambda: m.feols(F2, c, vcov={"CRV1": "sid"}).wildboottest(param="post", reps=999, seed=1))
    show(P, "regression table", lambda: m.etable([m.feols(F2, c)], type="md"))
    show(P, "fixed-effect values", lambda: m.feols(F2, c).fixef())
    show(P, "polars input", lambda: m.feols(F2, pl.from_pandas(c)))

show("fereg", "logit bias correction", lambda: fereg.feglm("pos ~ x1 + x2 | worker + year", j, family="logit").bias_corr(L=0))
show("pyfixest", "Gelbach decomposition", lambda: pf.feols("y ~ x1 + x2 | worker", j).decompose(decomp_var="x1", only_coef=True))
show("pyfixest", "randomization inference", lambda: pf.feols(F2, c).ritest(resampvar="post", reps=50, rng=np.random.default_rng(1)))

import hdfe_stream as h  # noqa: E402

P = "hdfe-stream"
k0 = dict(workdir=tempfile.mkdtemp(), verbose=False)
common(P, lambda f, d, **k: h.feols_stream(f, d, **k0, **k), lambda f, d, **k: h.fepois_stream(f, d, **k0, **k),
       lambda f, d, **k: h.feglm_stream(f, d, **k0, **k), C=pl.from_pandas)
q = pl.from_pandas(c)
show(P, "CRV3 one-way, nested FE only", lambda: h.feols_stream("l_homicide ~ post | sid", q, vcov={"CRV3": "sid"}, **k0))
show(P, "Driscoll-Kraay", lambda: h.feols_stream(F2, q, vcov="DK", **k0))
show(P, "wild cluster bootstrap, two-way FE", lambda: h.feols_stream(F2, q, vcov={"CRV1": "sid"}, bootcluster="sid", **k0).wildboottest(param="post", reps=999, seed=1))
show(P, "wild cluster bootstrap, nested FE only", lambda: h.feols_stream("l_homicide ~ post | sid", q, vcov={"CRV1": "sid"}, bootcluster="sid", **k0).wildboottest(param="post", reps=999, seed=1))
show(P, "regression table", lambda: h.etable([h.feols_stream(F2, q, **k0)]))
show(P, "pandas input", lambda: h.feols_stream(F2, c, **k0))

from fasthdfe import reghdfe  # noqa: E402

P = "fasthdfe"
kw = dict(y=["l_homicide"], x=["post"], data=c, print_stata_style_summary=False)
show(P, "two-way FE, default SE", lambda: reghdfe(fixedeffects=["sid", "year"], **kw))
show(P, "interacted FE", lambda: reghdfe(fixedeffects=["sid", "region#year"], **kw))
show(P, "fixed-effect values", lambda: reghdfe(fixedeffects=["sid", "year"], FEgen=True, **kw).fixed_effects)
show(P, "polars input", lambda: reghdfe(["l_homicide"], ["post"], ["sid", "year"], q, print_stata_style_summary=False))

from linearmodels.iv import AbsorbingLS, Interaction  # noqa: E402
from linearmodels.panel import PanelOLS, compare  # noqa: E402

P = "linearmodels"
d = c.set_index(["sid", "year"])
m1 = PanelOLS(d["l_homicide"], d[["post"]], entity_effects=True, time_effects=True)
show(P, "PanelOLS two-way FE, default SE", lambda: m1.fit())
show(P, "PanelOLS Driscoll-Kraay", lambda: m1.fit(cov_type="kernel"))
show(P, "PanelOLS fixed-effect values", lambda: m1.fit().estimated_effects)
show(P, "regression table (compare)", lambda: compare({"a": m1.fit()}))
cat = c[["sid"]].astype("category")
show(P, "AbsorbingLS varying slopes", lambda: AbsorbingLS(
    c["l_homicide"], c[["post"]], absorb=c[["sid", "year"]].astype("category"),
    interactions=Interaction(cat=cat, cont=c[["year"]].astype(float) - 2005)).fit())

import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.iolib.summary2 import summary_col  # noqa: E402

P = "statsmodels"
D2 = "l_homicide ~ post + C(sid) + C(year)"
show(P, "dummies, HC3", lambda: smf.ols(D2, c).fit(cov_type="HC3"))
show(P, "dummies, varying slopes", lambda: smf.ols("l_homicide ~ post + C(sid) * year + C(year)", c).fit())
show(P, "regression table (summary_col)", lambda: summary_col([smf.ols(D2, c).fit()]))
