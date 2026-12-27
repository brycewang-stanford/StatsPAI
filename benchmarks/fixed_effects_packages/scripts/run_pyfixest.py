import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import formula, run_all, target  # noqa: E402

import pyfixest as pf  # noqa: E402

warnings.simplefilter("ignore")
print("pyfixest", pf.__version__)


def vc(v):
    return {"iid": "iid", "hc1": "HC1"}[v] if isinstance(v, str) else {"CRV1": "+".join(v)}


def make(tight):
    def fit(case, df, spec):
        f = pf.fepois if spec[7] == "poisson" else pf.feols
        kw = {"weights": spec[4]} if spec[4] else {}
        if tight:
            kw["demeaner"] = pf.demeaners.LsmrDemeaner(fixef_atol=1e-12, fixef_btol=1e-12)
            if spec[7] == "poisson":
                kw["iwls_tol"] = 1e-12
                kw["iwls_maxiter"] = 100
        r = f(formula(case, "pf", ":"), data=df, vcov=vc(spec[5]), **kw)
        t = target(case)
        return r.coef()[t], r.se()[t], r.sample_info.n_obs

    return fit


import pyfixest.demeaners  # noqa: E402,F401

run_all("pyfixest", sys.argv[1], make(False))
run_all("pyfixest_tight", sys.argv[1], make(True))
