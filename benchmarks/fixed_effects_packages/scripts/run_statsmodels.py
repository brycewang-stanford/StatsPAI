"""Dummy-variable regression: the textbook way, and a check on the others."""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import run_all  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

warnings.simplefilter("ignore")
print("statsmodels", sm.__version__ if hasattr(sm, "__version__") else "")
import statsmodels  # noqa: E402

print("statsmodels", statsmodels.__version__)


def fit(case, df, spec):
    _, y, xs, fes, wt, v, iv, fam = spec
    if iv:
        raise NotImplementedError("no IV with fixed effects in the public API")
    parts = [df[xs].astype(float)]
    for f in fes:
        c = f.split("^")
        s = df[c[0]].astype(str) if len(c) == 1 else df[c[0]].astype(str) + "_" + df[c[1]].astype(str)
        parts.append(pd.get_dummies(s, prefix=f, drop_first=True, dtype=float))
    X = sm.add_constant(pd.concat(parts, axis=1))
    if fam == "poisson":
        m, extra = sm.GLM(df[y], X, family=sm.families.Poisson()), dict(tol=1e-12, maxiter=200)
    elif wt:
        m, extra = sm.WLS(df[y], X, weights=df[wt]), {}
    else:
        m, extra = sm.OLS(df[y], X), {}
    if v == "iid":
        r = m.fit(**extra)
    elif v == "hc1":
        r = m.fit(cov_type="HC1", **extra)
    else:
        g = df[v[0]].to_numpy() if len(v) == 1 else np.column_stack([pd.factorize(df[c])[0] for c in v])
        r = m.fit(cov_type="cluster", cov_kwds={"groups": g}, **extra)
    return r.params[xs[0]], r.bse[xs[0]], r.nobs


run_all("statsmodels", sys.argv[1], fit)
