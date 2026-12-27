"""paneldml. It draws its own folds, so the shared out-of-fold predictions go in through a learner that looks them up by row number."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
import paneldml
version("paneldml", "numpy", "scikit-learn")
class Lookup(RegressorMixin, BaseEstimator):
    def __init__(self, table=None): self.table = table
    def fit(self, X, y): return self
    def predict(self, X): return self.table[X[:, 0].astype(int)]
def oof(df, x, target, mk, rows=None):
    X, t, p = df[x].to_numpy(), df[target].to_numpy(), np.zeros(len(df))
    for tr, te in splits(df):
        tr = tr if rows is None else tr[rows[tr]]
        m = mk().fit(X[tr], t[tr]); p[te] = m.predict_proba(X[te])[:, 1] if hasattr(m, "predict_proba") else m.predict(X[te])
    return p
for case, (df, y, d, x) in CASES.items():
    D = df[d].to_numpy(); g0, g1, m = oof(df, x, y, LIN, D == 0), oof(df, x, y, LIN, D == 1), oof(df, x, d, LOGIT)
    F = {"y": df[y].to_numpy(float), "d": D.astype(float), "row": np.arange(len(df), dtype=float), "unit": np.arange(len(df)), "time": np.zeros(len(df), int)}
    def irm(estimand, norm):
        r = paneldml.IRM(F, "y", "d", ["row"], unit_id="unit", time_id="time", fe_strategy="none", estimand=estimand, normalize_ipw=norm,
                         ml_g0=Lookup(g0), ml_g1=Lookup(g1), ml_m=Lookup(m)).fit()
        return r.theta, r.se
    attempt(case, "irm_ate_linear", lambda: irm("ate", False)); attempt(case, "irm_ate_linear_normalized", lambda: irm("ate", True))
    attempt(case, "irm_att_linear", lambda: irm("att", False))
