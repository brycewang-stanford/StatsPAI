import sys
import warnings
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import run_all  # noqa: E402

import numpy as np  # noqa: E402
from fasthdfe import ppmlhdfe, reghdfe  # noqa: E402

warnings.simplefilter("ignore")
print("fasthdfe", version("fasthdfe"))


def fit(case, df, spec):
    _, y, xs, fes, wt, v, iv, fam = spec
    if iv:
        raise NotImplementedError("no IV")
    if wt:
        raise NotImplementedError("no weights argument")
    kw = dict(y=[y], x=list(xs), fixedeffects=[f.replace("^", "#") for f in fes], data=df.copy(),
              nt=2, print_stata_style_summary=False)
    kw["setype"] = {"iid": "homoskedastic", "hc1": "robust"}[v] if isinstance(v, str) else "cluster"
    if isinstance(v, list):
        kw["clustvars"] = v
    r = (ppmlhdfe if fam == "poisson" else reghdfe)(**kw)
    return np.ravel(r.params)[0], np.ravel(r.bse)[0], r.nobs


run_all("fasthdfe", sys.argv[1], fit)
