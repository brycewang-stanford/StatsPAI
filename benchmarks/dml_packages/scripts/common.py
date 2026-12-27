# exec-ed by every Python runner, because `python -I` drops the script folder from sys.path.
import sys, warnings
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.simplefilter("ignore")
DATA = sys.argv[1]
rd = lambda f: pd.read_csv(f"{DATA}/{f}.csv", float_precision="round_trip")
PEN, BON, SIM, CLU, DID = (rd(f) for f in ("pension", "bonus", "sim", "cluster", "did"))
XP = ["age", "inc", "educ", "fsize", "marr", "twoearn", "db", "pira", "hown"]
XB = [c for c in BON if c not in ("y", "d", "fold")]
X5, X4 = [f"x{i}" for i in range(1, 6)], [f"x{i}" for i in range(1, 5)]
# case -> data, outcome, treatment, controls
CASES = {"pension": (PEN, "net_tfa", "e401", XP), "bonus": (BON, "y", "d", XB), "sim": (SIM, "y", "d", X5)}

LIN = lambda: LinearRegression()
LOGIT = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, tol=1e-12, max_iter=5000, solver="newton-cholesky"))
RF = lambda: RandomForestRegressor(200, min_samples_leaf=20, max_features=3, random_state=0, n_jobs=2)
RFC = lambda: RandomForestClassifier(200, min_samples_leaf=20, max_features=3, random_state=0, n_jobs=2)

def splits(df, col="fold"):
    f = df[col].to_numpy()
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(f.max() + 1)]

def out(case, key, theta, se=None, **more):
    if se is None:
        print(f"RESULT {case} {key} {float(theta):.12g}", flush=True)
    else:
        print(f"RESULT {case} {key} {float(theta):.12g} {float(se):.12g}" + "".join(f" {k}={v}" for k, v in more.items()), flush=True)

def attempt(case, key, f):
    """Record a result, or the exact error the package raised."""
    try:
        r = f()
        out(case, key, *(r if isinstance(r, tuple) else (r,)))
    except Exception as e:
        print(f"ERROR {case} {key} {type(e).__name__}: {str(e).strip()[:400]!r}", flush=True)

def version(*names):
    from importlib.metadata import version as v
    for n in names:
        print("VERSION", n, v(n))
