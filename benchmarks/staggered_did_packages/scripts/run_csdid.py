import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import contextlib, io
import pandas as pd
import csdid
from csdid.att_gt import ATTgt
from importlib.metadata import version

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df  # 0 = never treated (R did convention)

def fit(df, s):
    # csdid .fit() defaults to bstrap=True (multiplier bootstrap); set bstrap=False for analytic SE
    with contextlib.redirect_stdout(io.StringIO()):   # aggte() prints a summary table
        o = ATTgt(yname=s["y"], gname=s["g"], idname=s["i"], tname=s["t"], data=df,
                  control_group="nevertreated").fit(est_method="dr", base_period="varying", bstrap=False)
        o.aggte(typec="simple", bstrap=False)
    return o.atte["overall_att"], o.atte["overall_se"]

run_all(load, fit, "csdid", version("csdid"))
