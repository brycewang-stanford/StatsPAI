"""Which IV options does each package accept? Every yes / no in the feature table that is about a call is printed here,
with the exact refusal. Usage: probe_features.py DATA_DIR. Numbers are not compared; see the run_*.py scripts for that."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import tempfile, polars as pl, pyfixest as pf, statspai as sp
from hdfe_stream import feols_stream
from linearmodels.iv import IV2SLS, IVGMM, IVGMMCUE, IVJIVE, IVLIML
a = ADH.copy(); a["z2"] = a[Z2] ** 2
def probe(name, f):
    try:
        print("OK  ", name, " ".join(str(f()).split())[:110])
    except Exception as e:
        print("NO  ", name, "|", type(e).__name__, " ".join(str(e).split())[:230])
f = f"{Y2} ~ {X2} + [{D2} ~ {Z2} + z2]"
probe("pyfixest two-way cluster", lambda: pf.feols(f, a, vcov={"CRV1": "statefip+division"}).se()[D2])
probe("pyfixest HC3", lambda: pf.feols(f, a, vcov="HC3").se()[D2])
probe("pyfixest CRV3", lambda: pf.feols(f, a, vcov={"CRV3": "statefip"}).se()[D2])
probe("pyfixest Newey-West", lambda: pf.feols(f, a, vcov="NW", vcov_kwargs={"time_id": "yr", "panel_id": "czone", "lag": 1}).se()[D2])
probe("pyfixest wild bootstrap", lambda: pf.feols(f, a, vcov={"CRV1": "statefip"}).wildboottest(param=D2, reps=99))
probe("pyfixest two endogenous", lambda: pf.feols(f"{Y2} ~ 1 + [{D2} + {X2} ~ {Z2} + z2]", a).coef())
print("     pyfixest attributes naming an over-identification or endogeneity test:", [x for x in dir(pf.feols(f, a)) if any(s in x.lower() for s in ("sarg", "overid", "hansen", "haus", "wu_"))])
pa = pl.from_pandas(a); k = dict(workdir=tempfile.mkdtemp(), verbose=False); h = f"{Y2} ~ {X2} | {D2} ~ {Z2} + z2"
probe("hdfe-stream two-way cluster", lambda: feols_stream(h, pa, vcov={"CRV1": "statefip+division"}, **k).tidy()["Std. Error"][-1])
probe("hdfe-stream CRV3", lambda: feols_stream(h, pa, vcov={"CRV3": "statefip"}, **k).tidy())
probe("hdfe-stream Newey-West", lambda: feols_stream(h, pa, vcov="NW", **k).tidy())
probe("hdfe-stream wild bootstrap", lambda: feols_stream(h, pa, vcov={"CRV1": "statefip"}, bootcluster="statefip", **k).wildboottest(param=D2, reps=99))
probe("hdfe-stream two endogenous", lambda: feols_stream(f"{Y2} ~ 1 | {D2} + {X2} ~ {Z2} + z2", pa, **k).iv_diag["sanderson_windmeijer"])
g = f"{Y2} ~ 1 + {X2} + [{D2} ~ {Z2} + z2]"
probe("linearmodels two-way cluster", lambda: IV2SLS.from_formula(g, a).fit(cov_type="clustered", clusters=a[["statefip", "division"]]).std_errors[D2])
probe("linearmodels kernel (HAC)", lambda: IV2SLS.from_formula(g, a).fit(cov_type="kernel").std_errors[D2])
for K in (IVLIML, IVGMM, IVGMMCUE, IVJIVE):
    probe(f"linearmodels {K.__name__}", lambda: K.from_formula(g, a).fit().params[D2])
s = f"{Y2} ~ ({D2} ~ {Z2} + z2) + {X2}"
probe("statspai two-way cluster", lambda: sp.ivreg(s, a, cluster=["statefip", "division"]).std_errors[D2])
for v in ("hc3", "cr2", "cr3", "wild"):
    probe(f"statspai {v}", lambda: sp.ivreg(s, a, vce=v, cluster=None if v == "hc3" else "statefip", seed=1).std_errors[D2])
probe("statspai HAC", lambda: sp.ivreg(s, a, vce="hac", hac_lags=1).std_errors[D2])
for m in ("liml", "fuller", "gmm", "jive", "cue"):
    probe(f"statspai method={m}", lambda: sp.iv(s, a, method=m).params[D2])
probe("statspai two endogenous", lambda: sp.ivreg(f"{Y2} ~ ({D2} + {X2} ~ {Z2} + z2)", a).params.to_dict())
for fn in ("effective_f_test", "anderson_rubin_test", "anderson_rubin_ci", "weakrobust", "iv_diag"):
    import inspect; ps = inspect.signature(getattr(sp, fn)).parameters
    print(f"     statspai {fn}: weights argument {'weights' in ps}, absorb argument {'absorb' in ps}, cluster argument {'cluster' in ps}")
