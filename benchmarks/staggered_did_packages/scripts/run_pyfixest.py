import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import pyfixest as pf

# pyfixest has no Callaway-Sant'Anna ATT(g,t) estimator; the CS fit is reported as N/A.
def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df

def fit(df, s):
    raise NotImplementedError("pyfixest offers no Callaway-Sant'Anna estimator (event_study() supports 'twfe', 'did2s', 'saturated')")

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    r = {}
    try:
        m = pf.event_study(df, yname="l_homicide", idname="sid", tname="year", gname="gvar", estimator="did2s")
        t = m.tidy(); r["gardner_did2s"] = {"att": float(t["Estimate"].iloc[0]), "se": float(t["Std. Error"].iloc[0]), "term": str(t.index[0])}
    except Exception as e:
        r["gardner_did2s"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        m = pf.event_study(df, yname="l_homicide", idname="sid", tname="year", gname="gvar", estimator="saturated")
        r["saturated_sun_abraham_aggregate"] = str(m.aggregate())[:1500]
    except Exception as e:
        r["saturated_sun_abraham"] = {"error": f"{type(e).__name__}: {e}"}
    return r

run_all(load, fit, "pyfixest", pf.__version__, extra)
