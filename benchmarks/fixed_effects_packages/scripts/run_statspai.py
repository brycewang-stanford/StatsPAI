import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import formula, run_all, target  # noqa: E402

import statspai as sp  # noqa: E402

warnings.simplefilter("ignore")
print("statspai", sp.__version__, sp.fast.backend_info())


def vc(v):
    return {"iid": "iid", "hc1": "HC1"}[v] if isinstance(v, str) else {"CRV1": "+".join(v)}


def fit(case, df, spec):
    f = sp.fepois if spec[7] == "poisson" else sp.feols
    kw = {"weights": spec[4]} if spec[4] else {}
    r = f(formula(case), data=df, vcov=vc(spec[5]), **kw)
    print("  engine", case, r.model_info.get("backend"))
    t = target(case)
    return r.params[t], r.std_errors[t], r.nobs


def fit_reghdfe(case, df, spec):
    """sp.hdfe_ols: reghdfe's formula and degrees-of-freedom rules."""
    if spec[7] == "poisson":
        raise NotImplementedError("least squares only")
    kw = {"weights": spec[4]} if spec[4] else {}
    if isinstance(spec[5], list):
        kw["cluster"] = spec[5] if len(spec[5]) > 1 else spec[5][0]
    elif spec[5] == "hc1":
        kw["vce"] = "robust"
    r = sp.hdfe_ols(formula(case), df, **kw)
    t = target(case)
    return r.params[t], r.std_errors[t], r.nobs


run_all("statspai", sys.argv[1], fit)
run_all("statspai_hdfe_ols", sys.argv[1], fit_reghdfe)
