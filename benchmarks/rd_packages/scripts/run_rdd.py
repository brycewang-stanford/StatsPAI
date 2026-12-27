"""rdd 0.0.3 on Senate: Imbens-Kalyanaraman bandwidth, then its documented rdd() call."""
import sys
from importlib.metadata import version
import pandas as pd
from rdd import rdd
d = pd.read_csv(sys.argv[1] + "/senate.csv").dropna()
print("rdd", version("rdd"), "pandas", version("pandas"))
h = rdd.optimal_bandwidth(d["y"], d["x"], cut=0); print("IK bandwidth", h)
for lab, bw in (("own IK bandwidth", h), ("h = 17.75", 17.75)):
    w = rdd.truncated_data(d, "x", bw, cut=0)
    f = rdd.rdd(w, "x", "y", cut=0, verbose=True).fit()
    print(lab, "n", int(f.nobs), "estimate", f.params["TREATED"], "se", f.bse["TREATED"], "terms", list(f.params.index))
