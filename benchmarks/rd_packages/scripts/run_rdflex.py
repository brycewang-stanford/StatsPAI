"""Covariate adjustment by machine learning on Senate: DoubleML RDFlex and StatsPAI rd_flex, ten fold splits each."""
import sys, warnings
warnings.filterwarnings("ignore")
import doubleml as dml, numpy as np, pandas as pd, statspai as sp
from doubleml.rdd import RDFlex
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
Z = ["class", "termshouse", "termssenate"]
d = pd.read_csv(sys.argv[1] + "/senate_covs.csv").dropna().reset_index(drop=True)
d["treated"] = (d["x"] >= 0).astype(float)
print("DoubleML", dml.__version__, "statspai", sp.__version__, "n", len(d))
def line(lab, r):
    c = r.model_info["conventional"]; print(f"{lab}: conv {c['estimate']:.4f} se {c['se']:.4f} robust {r.estimate:.4f} se {r.se:.4f}")
line("sp.rdrobust, no covariates, same rows", sp.rdrobust(d, y="y", x="x", c=0))
line("sp.rdrobust(covs=), same rows", sp.rdrobust(d, y="y", x="x", c=0, covs=Z))
f = sp.rd_flex(d, y="y", x="x", c=0, W=Z, random_state=0)
print(f"statspai rd_flex, default learner (boost), seed 0: robust {f.estimate:.4f} se {f.se:.4f}, out-of-sample R2 {f.model_info['flex']['r2_y']:.4f}, its own var_reduction {f.model_info['flex']['var_reduction']:.4f}")
for lab, make in (("linear regression", lambda k: LinearRegression()),
                  ("random forest", lambda k: RandomForestRegressor(n_estimators=100, min_samples_leaf=20, random_state=k))):
    A, S = [], []
    for k in range(10):
        np.random.seed(k)
        data = dml.DoubleMLRDDData(d, y_col="y", d_cols="treated", score_col="x", x_cols=Z)
        m = RDFlex(data, ml_g=make(k), fuzzy=False, cutoff=0, n_folds=5, n_rep=1).fit()
        if k == 0 and lab.startswith("lin"): print(m)
        A.append([np.ravel(m.coef)[0], np.ravel(m.se)[0], np.ravel(m.coef)[2], np.ravel(m.se)[2]])
        r = sp.rd_flex(d, y="y", x="x", c=0, W=Z, sklearn_estimator=make(k), n_folds=5, random_state=k)
        c = r.model_info.get("conventional", {}); S.append([c.get("estimate", np.nan), c.get("se", np.nan), r.estimate, r.se])
    for p, M in (("DoubleML RDFlex", A), ("statspai rd_flex", S)):
        M = np.array(M); print(f"{lab:18s} {p:17s} conv, se, robust, se: mean {M.mean(0).round(4)} min {M.min(0).round(4)} max {M.max(0).round(4)}")
