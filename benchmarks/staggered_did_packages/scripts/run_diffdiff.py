import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import diff_diff as dd

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df  # 0 = never treated (documented)

def fit(df, s):
    # Defaults already match R did: never_treated, dr, base_period='varying', n_bootstrap=0 (analytic)
    est = dd.CallawaySantAnna(control_group="never_treated", estimation_method="dr",
                              base_period="varying", n_bootstrap=0)
    r = est.fit(df, outcome=s["y"], unit=s["i"], time=s["t"], first_treat=s["g"])
    a = r.aggregate("simple")          # documented post-fit aggregation; equals r.att / r.se
    return a.att[0], a.se[0]

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    kw = dict(outcome="l_homicide", unit="sid", time="year", first_treat="gvar")
    r = {}
    for name, est in [("did_imputation_bjs", dd.ImputationDiD()), ("gardner_did2s", dd.TwoStageDiD()),
                      ("sun_abraham", dd.SunAbraham())]:
        try:
            res = est.fit(df, **kw); r[name] = {"att": float(res.overall_att if hasattr(res, "overall_att") else res.att),
                                                "se": float(res.overall_se if hasattr(res, "overall_se") else res.se)}
        except Exception as e:
            r[name] = {"error": f"{type(e).__name__}: {e}"}
    return r

run_all(load, fit, "diff-diff", dd.__version__, extra)
