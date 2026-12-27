"""Write smoking.csv from StatsPAI's bundled Proposition 99 panel, and hash the three files. Usage: make_data.py <dir>"""
import hashlib, os, sys, warnings
import pandas as pd
import statspai as sp
D = sys.argv[1]
d = sp.datasets.california_prop99()
d["year"] = d["year"].astype(int)
d.sort_values(["state", "year"]).to_csv(os.path.join(D, "smoking.csv"), index=False)
for f, u in (("smoking.csv", "state"), ("basque.csv", "region"), ("germany.csv", "country")):
    p = os.path.join(D, f); x = pd.read_csv(p)
    print(f, "rows", len(x), "units", x[u].nunique(), "years", x.year.min(), x.year.max(), "treated from",
          int(x[x.treated == 1].year.min()), "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
    print("  columns", list(x.columns))
