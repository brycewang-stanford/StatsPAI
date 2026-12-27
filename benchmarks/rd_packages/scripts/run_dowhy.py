"""DoWhy's regression discontinuity estimator on Senate: an instrumental-variable (Wald) estimate inside a given window."""
import sys, warnings
warnings.filterwarnings("ignore")
import dowhy, numpy as np, pandas as pd
from dowhy import CausalModel
d = pd.read_csv(sys.argv[1] + "/senate.csv").dropna().reset_index(drop=True)
d["t"] = (d["x"] >= 0)
m = CausalModel(d, treatment="t", outcome="y", instruments=["x"])
e = m.identify_effect(proceed_when_unidentifiable=True)
for h in (17.75, 5.0):
    r = m.estimate_effect(e, method_name="iv.regression_discontinuity",
                          method_params={"rd_variable_name": "x", "rd_threshold_value": 0.0, "rd_bandwidth": h})
    w = d[d["x"].abs() <= h]
    print("DoWhy", dowhy.__version__, "bandwidth", h, "estimate", r.value,
          "| cov(y, x) / cov(t, x) in the window", np.cov(w["y"], w["x"])[0, 1] / np.cov(w["t"].astype(float), w["x"])[0, 1])
