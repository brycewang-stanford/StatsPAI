"""EconML on the shared folds and learners. DoWhy is run at the end, because its DML goes through EconML."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
from econml.dml import LinearDML
from econml.dr import LinearDRLearner
from econml.inference import StatsModelsInference, StatsModelsInferenceDiscrete
from econml.iv.dml import OrthoIV
version("econml", "dowhy", "numpy", "scikit-learn")

class PerArm(RegressorMixin, BaseEstimator):
    """One outcome regression per arm. DRLearner passes the arm as the last column(s) and fits one pooled model otherwise."""
    def __init__(self, base): self.base = base
    def fit(self, Z, y):
        self.m_ = [clone(self.base).fit(Z[Z[:, -1] == a, :-1], y[Z[:, -1] == a]) for a in (0, 1)]; return self
    def predict(self, Z):
        return np.where(Z[:, -1] == 1, self.m_[1].predict(Z[:, :-1]), self.m_[0].predict(Z[:, :-1]))

def r(m): i = m.intercept__inference(); return float(np.ravel(i.point_estimate)[0]), float(np.ravel(i.stderr)[0])
def lin(df, y, d, x, my, mt, disc, cov="HC1", **k):
    m = LinearDML(model_y=my, model_t=mt, discrete_treatment=disc, cv=splits(df), random_state=0)
    m.fit(df[y].to_numpy(), df[d].to_numpy(), X=None, W=df[x].to_numpy(), inference=StatsModelsInference(cov_type=cov), **k); return m
def dr(df, y, d, x, my, mp, cov="HC1", **k):
    m = LinearDRLearner(model_regression=my, model_propensity=mp, cv=splits(df), random_state=0, **k)
    m.fit(df[y].to_numpy(), df[d].to_numpy().astype(int), X=None, W=df[x].to_numpy(), inference=StatsModelsInferenceDiscrete(cov_type=cov)); return m
def rd1(m): i = m.intercept__inference(T=1); return float(np.ravel(i.point_estimate)[0]), float(np.ravel(i.stderr)[0])

for case, (df, y, d, x) in CASES.items():
    attempt(case, "plr_linear", lambda: r(lin(df, y, d, x, LIN(), LIN(), False)))
    attempt(case, "plr_linear_hc0", lambda: r(lin(df, y, d, x, LIN(), LIN(), False, "HC0")))
    attempt(case, "plr_logit", lambda: r(lin(df, y, d, x, LIN(), LOGIT(), True)))
    attempt(case, "plr_rf", lambda: r(lin(df, y, d, x, RF(), RFC(), True)))
    attempt(case, "irm_ate_linear", lambda: rd1(dr(df, y, d, x, PerArm(LIN()), LOGIT(), min_propensity=0.01)))
    attempt(case, "irm_ate_linear_hc0", lambda: rd1(dr(df, y, d, x, PerArm(LIN()), LOGIT(), "HC0", min_propensity=0.01)))
    attempt(case, "irm_ate_linear_pooled", lambda: rd1(dr(df, y, d, x, LIN(), LOGIT(), min_propensity=0.01)))
    attempt(case, "irm_ate_linear_own_clip", lambda: rd1(dr(df, y, d, x, PerArm(LIN()), LOGIT())))
    attempt(case, "irm_ate_rf", lambda: rd1(dr(df, y, d, x, PerArm(RF()), RFC(), min_propensity=0.01)))

def ortho(**k):
    m = OrthoIV(model_y_xw=LIN(), model_t_xw=LIN(), model_z_xw=LIN(), cv=splits(PEN), random_state=0, **k)
    m.fit(PEN["net_tfa"].to_numpy(), PEN["p401"].to_numpy(), Z=PEN["e401"].to_numpy(), X=None, W=PEN[XP].to_numpy())
    i = m.intercept__inference(); return float(np.ravel(i.point_estimate)[0]), float(np.ravel(i.stderr)[0])
attempt("pension", "pliv_linear", ortho)

attempt("cluster", "plr_iid", lambda: r(lin(CLU, "y", "d1", X5, LIN(), LIN(), False)))
attempt("cluster", "plr_groups_argument", lambda: r(lin(CLU, "y", "d1", X5, LIN(), LIN(), False, groups=CLU["g"].to_numpy())))
two = LinearDML(model_y=LIN(), model_t=LIN(), cv=splits(CLU), random_state=0).fit(CLU["y"].to_numpy(), CLU[["d1", "d2"]].to_numpy(), X=None, W=CLU[X5].to_numpy())
i = two.intercept__inference()
for k, name in enumerate(("d1", "d2")): out("cluster", f"two_treatments_{name}", i.point_estimate[k], i.stderr[k])

m = lin(PEN, "net_tfa", "e401", XP, LIN(), LIN(), False)
out("pension", "sens_plr_bounds", *np.ravel(m.sensitivity_interval(alpha=0.05, c_y=0.03, c_t=0.03, rho=1.0, interval_type="theta")))
out("pension", "sens_plr_ci_alpha10", *np.ravel(m.sensitivity_interval(alpha=0.10, c_y=0.03, c_t=0.03, rho=1.0, interval_type="ci")))
out("pension", "sens_plr_rv", m.robustness_value(alpha=0.10, interval_type="theta"), m.robustness_value(alpha=0.10, interval_type="ci"))
m = dr(PEN, "net_tfa", "e401", XP, PerArm(LIN()), LOGIT(), min_propensity=0.01)
out("pension", "sens_irm_bounds", *np.ravel(m.sensitivity_interval(T=1, alpha=0.05, c_y=0.03, c_t=0.03, rho=1.0, interval_type="theta")))
out("pension", "sens_irm_ci_alpha10", *np.ravel(m.sensitivity_interval(T=1, alpha=0.10, c_y=0.03, c_t=0.03, rho=1.0, interval_type="ci")))

import dowhy
def dw():
    M = dowhy.CausalModel(PEN[["net_tfa", "e401", *XP]], treatment="e401", outcome="net_tfa", common_causes=XP)
    e = M.estimate_effect(M.identify_effect(proceed_when_unidentifiable=True), method_name="backdoor.econml.dml.LinearDML", target_units="ate",
        method_params={"init_params": {"model_y": LIN(), "model_t": LIN(), "cv": splits(PEN), "random_state": 0}, "fit_params": {"inference": "statsmodels"}})
    return float(e.value)
attempt("pension", "dowhy_linear_dml", dw)
