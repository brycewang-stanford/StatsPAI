"""Shared specifications. Each run_*.py defines fit functions and calls run(). Read with exec, so that every script
runs under `python -I`. Every package gets the same CSV bytes and reports donor weights, V and the yearly gaps."""
import json, os, sys, time, traceback, warnings
import numpy as np, pandas as pd

DATA = sys.argv[1]
R = lambda a, b, by=1: list(range(a, b + 1, by))
ADH = [("lnincome", R(1980, 1988)), ("age15to24", R(1980, 1988)), ("retprice", R(1980, 1988)), ("beer", R(1984, 1988)),
       ("cigsale", [1975]), ("cigsale", [1980]), ("cigsale", [1988])]
BASQUE = [(v, R(1964, 1969)) for v in ("school.illit", "school.prim", "school.med", "school.high", "school.post.high", "invest")] \
    + [("gdpcap", R(1960, 1969))] \
    + [(v, R(1961, 1969, 2)) for v in ("sec.agriculture", "sec.energy", "sec.industry", "sec.construction", "sec.services.venta",
                                       "sec.services.nonventa")] + [("popdens", [1969])]
GERMANY = [("gdp", R(1981, 1990)), ("trade", R(1981, 1990)), ("infrate", R(1981, 1990)), ("industry", R(1981, 1989)),
           ("schooling", [1980, 1985])]
S = dict(file="smoking.csv", unit="state", time="year", y="cigsale", treated="California", first=1970, t0=1989)
Q = dict(file="basque.csv", unit="region", time="year", y="gdpcap", treated="Basque Country (Pais Vasco)", first=1955, t0=1970)
G = dict(file="germany.csv", unit="country", time="year", y="gdp", treated="West Germany", first=1960, t0=1991)
# *_out: donor weights fitted to every pre-treatment outcome, no predictors (a convex problem).
# *_pred: the published predictor recipe, V chosen by the package, fit judged on the whole pre-period.
SPECS = {"smoking_out": dict(S, pred=None), "basque_out": dict(Q, pred=None), "germany_out": dict(G, pred=None),
         "smoking_pred": dict(S, pred=ADH), "basque_pred": dict(Q, pred=BASQUE), "germany_pred": dict(G, pred=GERMANY)}


class NotOffered(Exception):
    pass


def load(s):
    return pd.read_csv(os.path.join(DATA, s["file"]))


def wide(df, s, v=None):
    return df.pivot(index=s["time"], columns=s["unit"], values=v or s["y"])


def predictors(df, s):
    """K x units matrix of predictor values (means over the listed years)."""
    return pd.DataFrame({f"{v}_{ys[0]}_{ys[-1]}": wide(df, s, v).loc[ys].mean() for v, ys in s["pred"]}).T


def num(x):
    if isinstance(x, dict):
        return {str(k): num(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        return [num(v) for v in x]
    return x if isinstance(x, (str, bool)) or x is None else float(x)


def run(package, version, fits, only=None):
    """fits: {label: function(df, spec) -> dict}. A result may hold w (dict), v (list), gaps (dict year -> gap), extra keys."""
    print("package", package, version, "python", sys.version.split()[0], flush=True)
    for name, s in SPECS.items():
        if only and name not in only:
            continue
        for label, f in fits.items():
            df = load(s); rec = dict(package=package, version=version, call=label, spec=name); t = time.time()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    out = f(df, s)
                    if out is None:
                        continue
                    if isinstance(out.get("w"), dict):
                        out["w"] = {k: v for k, v in out["w"].items() if abs(float(v)) > 1e-9}
                    rec.update({k: num(v) for k, v in out.items()})
                except NotOffered as e:
                    rec["not_offered"] = str(e)
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"; traceback.print_exc()
            rec["minutes_or_seconds"] = "minutes" if time.time() - t > 60 else "seconds"
            rec["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:240]}" for x in w})
            print("JSON " + json.dumps(rec), flush=True)
