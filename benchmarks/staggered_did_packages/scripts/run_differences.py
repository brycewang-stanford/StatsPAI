import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import numpy as np, pandas as pd
import differences
from importlib.metadata import version

def load(path, s):
    df = pd.read_csv(path)
    g = df[s["g"]].astype(float)
    df["cohort"] = np.where(g == 0, np.nan, g)       # documented: never treated must be NaN, not 0
    return df.set_index([s["i"], s["t"]])           # documented: index = [entity, time]

def fit(df, s):
    att = differences.ATTgt(data=df, cohort_column="cohort", base_period="varying")
    # fit() signature default est_method is "reg" (docstring says "dr-mle"); set "dr" explicitly.
    att.fit(formula=s["y"], est_method="dr", control_group="never_treated", boot_iterations=0, progress_bar=False)
    a = att.aggregate("simple")
    return a[("SimpleAggregation", "", "ATT")].iloc[0], a[("SimpleAggregation", "analytic", "std_error")].iloc[0]

run_all(load, fit, "differences", version("differences"))
