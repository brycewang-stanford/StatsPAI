import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import statspai as sp

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df

def fit(df, s):
    # R did defaults except base_period (StatsPAI default 'universal'; R 'varying'; does not change post cells)
    cs = sp.callaway_santanna(df, y=s["y"], g=s["g"], t=s["t"], i=s["i"],
                              control_group="nevertreated", estimator="dr", base_period="varying")
    a = sp.aggte(cs, type="simple")
    return a.estimate, a.se

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    r = {}
    def tryit(name, f):
        try:
            res = f(); r[name] = {"att": float(res.estimate), "se": float(res.se)}
        except Exception as e:
            r[name] = {"error": f"{type(e).__name__}: {e}"}
    tryit("sun_abraham", lambda: sp.sun_abraham(df, y="l_homicide", g="gvar", t="year", i="sid"))
    tryit("did_imputation_bjs", lambda: sp.did_imputation(df, y="l_homicide", group="sid", time="year", first_treat="gvar"))
    tryit("gardner_did2s", lambda: sp.gardner_did(df, y="l_homicide", group="sid", time="year", first_treat="gvar"))
    return r

run_all(load, fit, "statspai", sp.__version__, extra)
