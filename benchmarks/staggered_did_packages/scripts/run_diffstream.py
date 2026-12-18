import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import polars as pl
import diff_stream as ds
from importlib.metadata import version

def load(path, s):
    # documented: data is polars DataFrame / LazyFrame / Parquet path; cohort 0 or null = never treated
    return pl.read_csv(path).with_columns(pl.col(s["g"]).cast(pl.Int64))

def tidy_row(res):
    t = res.tidy().row(0, named=True); return t["Estimate"], t["Std. Error"]

def fit(df, s):
    # Defaults: never_treated, doubly_robust, base_period='varying', vcov='CRV0' (= R did's analytic SE)
    f = ds.did_callaway_santanna(f"{s['y']} ~ 1", df, panel=(s["i"], s["t"]), cohort=s["g"],
                                 control_group="never_treated", adjustment="doubly_robust", base_period="varying")
    return tidy_row(f.aggregate("overall"))

def extra():
    df = pl.read_csv(os.path.join(DATA, "castle.csv")).with_columns(pl.col("gvar").cast(pl.Int64))
    kw = dict(panel=("sid", "year"), cohort="gvar")
    r = {}
    for name, f in [("did_imputation_bjs", lambda: ds.did_bjs("l_homicide ~ 1", df, **kw).aggregate("overall")),
                    ("gardner_did2s", lambda: ds.did_two_stage("l_homicide ~ 1", df, event_study=False, **kw)),
                    ("sun_abraham", lambda: ds.did_sun_abraham("l_homicide ~ 1", df, **kw).aggregate("overall"))]:
        try:
            a, se = tidy_row(f()); r[name] = {"att": a, "se": se}
        except Exception as e:
            r[name] = {"error": f"{type(e).__name__}: {e}"}
    return r

run_all(load, fit, "diff-stream", version("diff-stream"), extra)
