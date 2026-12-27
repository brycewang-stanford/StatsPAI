"""Causalis (IRM, IIVM). random_state=1 with five stratified folds rebuilds the shared folds of pension.csv and bonus.csv."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from causalis.data_contracts import CausalData
from causalis.scenarios.unconfoundedness import IRM
version("causalis", "numpy", "scikit-learn")
se = lambda m: (m.coef_[0], m.se_[0])
for case in ("pension", "bonus"):
    df, y, d, x = CASES[case]
    def go(g, m, score="ATE", **k):
        D = CausalData.from_df(df[[y, d, *x]].astype({d: int}), treatment=d, outcome=y, confounders=x)
        i = IRM(D, ml_g=g, ml_m=m, n_folds=5, random_state=1, **k).fit(); i.estimate(score=score); return se(i)
    attempt(case, "irm_ate_linear", lambda: go(LIN(), LOGIT()))
    attempt(case, "irm_att_linear", lambda: go(LIN(), LOGIT(), "ATTE"))
    attempt(case, "irm_ate_linear_normalized", lambda: go(LIN(), LOGIT(), normalize_ipw=True))
    attempt(case, "irm_ate_rf", lambda: go(RF(), RFC()))
    attempt(case, "irm_att_rf", lambda: go(RF(), RFC(), "ATTE"))
class PerZ(BaseEstimator):
    """Causalis fits one model with the instrument as the first column. This wrapper fits one model per instrument arm instead, as DoubleML and StatsPAI do."""
    def __init__(self, base=None): self.base = base
    def fit(self, Z, y):
        self.m_ = {}
        for a in (0, 1):
            k = Z[:, 0] == a; self.m_[a] = float(y[k][0]) if np.ptp(y[k]) == 0 else clone(self.base).fit(Z[k, 1:], y[k])
        self.classes_ = np.unique(y); return self
    def _p(self, Z, f):
        o = np.empty(len(Z))
        for a, m in self.m_.items():
            k = Z[:, 0] == a
            if k.any(): o[k] = m if isinstance(m, float) else f(m, Z[k, 1:])
        return o
class PerZReg(RegressorMixin, PerZ):
    def predict(self, Z): return self._p(Z, lambda m, x: m.predict(x))
class PerZClf(ClassifierMixin, PerZ):
    def predict_proba(self, Z): q = self._p(Z, lambda m, x: m.predict_proba(x)[:, 1]); return np.column_stack([1 - q, q])
    def predict(self, Z): return (self.predict_proba(Z)[:, 1] > .5).astype(int)
def late(g, r):
    from causalis.data_contracts.iv_causal_data import IVCausalData
    from causalis.scenarios.iv import IIVM
    D = IVCausalData.from_df(PEN[["net_tfa", "p401", "e401", *XP]].astype({"p401": int, "e401": int}), treatment="p401", outcome="net_tfa", instruments="e401", confounders=XP)
    i = IIVM(D, ml_g=g, ml_m=LOGIT(), ml_r=r, n_folds=5, random_state=1).fit(); i.estimate(); return se(i)
# it stratifies the folds on instrument and treatment jointly
attempt("pension", "iivm_linear_folds_zd_pooled", lambda: late(LIN(), LOGIT()))
attempt("pension", "iivm_linear_folds_zd", lambda: late(PerZReg(LIN()), PerZClf(LOGIT())))
