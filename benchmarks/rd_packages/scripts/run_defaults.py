"""What a call with only data, outcome and running variable does. Also a few feature checks that need a run."""
import sys, traceback, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
D = sys.argv[1]
s = pd.read_csv(D + "/senate.csv"); d = s.dropna(); c = pd.read_csv(D + "/senate_covs.csv").dropna().reset_index(drop=True)
def show(lab, f):
    try: print(f"{lab}: {f()}")
    except Exception as e: print(f"{lab}: {type(e).__name__}: {str(e)[:200]}")
if len(sys.argv) > 2:
    import rdrobust_rust as rr
    f8 = lambda v: np.ascontiguousarray(v, dtype=np.float64)
    show("rdrobust-rust with missing y", lambda: rr.rdrobust(f8(s.y), f8(s.x))["coef"])
    sys.exit()
import diff_diff as dd, doubleml as dml, rdhonest, rdlocrand, rdmulti, rdhte, rd2d, rdrobust, statspai as sp
from doubleml.rdd import RDFlex
from sklearn.linear_model import LinearRegression
r = sp.rdrobust(s, y="y", x="x"); print("statspai headline .estimate .se .ci:", r.estimate, r.se, r.ci)
r = dd.RegressionDiscontinuity().fit(s, outcome="y", running="x"); print("diff-diff headline .att .se .conf_int:", r.att, r.se, r.conf_int)
r = rdrobust.rdrobust(s.y, s.x); print("rdrobust, printed object:"); print(str(r)[:2600])
show("rdhonest with missing y", lambda: rdhonest.rd_honest(Y=s.y.values, X=s.x.values).coefficients["estimate"].iloc[0])
def flex(cluster=False, **kw):
    e = c.assign(t=(c.x >= 0).astype(float))
    data = dml.DoubleMLRDDData(e, y_col="y", d_cols="t", score_col="x", x_cols=["class", "termshouse", "termssenate"],
                               cluster_cols="state_id" if cluster else None)
    np.random.seed(0); m = RDFlex(data, ml_g=LinearRegression(), **kw).fit(); return m.coef.ravel(), m.se.ravel()
show("RDFlex", flex); show("RDFlex, cluster_cols", lambda: flex(True)); show("RDFlex, deriv=1", lambda: flex(deriv=1, p=2))
show("rdhonest, cluster", lambda: rdhonest.rd_honest(Y=c.y.values, X=c.x.values, h=10.0, M=0.1, se_method="EHW", clusterid=c.state_id.values).coefficients["std.error"].iloc[0])
show("rdhonest, covariates", lambda: rdhonest.rd_honest(Y=c.y.values, X=c.x.values, h=10.0, M=0.1, covs=c[["class", "termshouse", "termssenate"]].values).coefficients[["estimate", "std.error"]].iloc[0].tolist())
q = pd.read_csv(D + "/rcp.csv")
fz = lambda **kw: rdhonest.rd_honest(Y=q.y.values, X=q.x.values, D=q.d.values, h=10.0, M=np.array([0.001, 0.001]), **kw).coefficients[["estimate", "std.error"]].iloc[0].tolist()
show("rdhonest, fuzzy (rcp, h=10), default nn variance", fz)
show("rdhonest, fuzzy (rcp, h=10), se_method='EHW'", lambda: fz(se_method="EHW"))
show("rdhte exists", lambda: rdhte.rdhte(y=c.y, x=c.x, covs_hte=(c["class"] == 1).astype(float)).coef.tolist())
