import sys
import warnings
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import formula, run_all, target  # noqa: E402

import fereg  # noqa: E402

warnings.simplefilter("ignore")
print("fereg", version("fereg"))


def vc(v):
    return {"iid": "iid", "hc1": "HC1"}[v] if isinstance(v, str) else {"CRV1": "+".join(v)}


def make(tight):
    def fit(case, df, spec):
        f = fereg.fepois if spec[7] == "poisson" else fereg.feols
        kw = {"weights": spec[4]} if spec[4] else {}
        if tight:
            kw["fixef_tol"] = 1e-12
            if spec[7] == "poisson":
                kw["iwls_tol"] = 1e-12
                kw["iwls_maxiter"] = 100
        r = f(formula(case), data=df, vcov=vc(spec[5]), nthreads=2, **kw)
        t = target(case)
        return r.coef()[t], r.se()[t], r._N

    return fit


run_all("fereg", sys.argv[1], make(False))
run_all("fereg_tight", sys.argv[1], make(True))
