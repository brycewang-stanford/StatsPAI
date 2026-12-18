import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import moderndid as did
from importlib.metadata import version

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df  # 0 = never treated (documented)

def fit(df, s):
    # Defaults: est_method='dr', control_group='nevertreated', base_period='varying', boot=False (analytic)
    r = did.att_gt(data=df, yname=s["y"], tname=s["t"], idname=s["i"], gname=s["g"],
                   est_method="dr", control_group="nevertreated", base_period="varying", boot=False)
    a = did.aggte(r, type="simple", boot=False)
    return a.overall_att, a.overall_se

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    out = {}
    for base in ("varying", "universal"):   # R HonestDiD needs a universal base; check moderndid's behaviour on both
        try:
            r = did.att_gt(data=df, yname="l_homicide", tname="year", idname="sid", gname="gvar", base_period=base)
            es = did.aggte(r, type="dynamic")
            h = did.honest_did(es, event_time=0, sensitivity_type="smoothness")
            out[f"honest_did_{base}"] = str(h)[:1500]
        except Exception as e:
            out[f"honest_did_{base}"] = {"error": f"{type(e).__name__}: {e}"}
    return out

run_all(load, fit, "moderndid", version("moderndid"), extra)
