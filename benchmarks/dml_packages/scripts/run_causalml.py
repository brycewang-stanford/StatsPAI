"""CausalML R-learner. With a constant effect model it solves the partially linear score, so it can be put next to the others."""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
from sklearn.dummy import DummyRegressor
from causalml.inference.meta import BaseDRRegressor, BaseRRegressor
version("causalml", "numpy", "scikit-learn")

def oof(df, d, x, mk):
    p = np.zeros(len(df)); X, D = df[x].to_numpy(), df[d].to_numpy()
    for tr, te in splits(df):
        m = mk().fit(X[tr], D[tr]); p[te] = m.predict_proba(X[te])[:, 1] if hasattr(m, "predict_proba") else m.predict(X[te])
    return p
def rl(df, y, d, x, g, m):
    # random_state=1 with five stratified folds rebuilds the shared folds of pension.csv and bonus.csv
    a, lo, hi = BaseRRegressor(outcome_learner=g, effect_learner=DummyRegressor(), n_fold=5, random_state=1).estimate_ate(
        df[x].to_numpy(), df[d].to_numpy().astype(int), df[y].to_numpy(), p=oof(df, d, x, m))
    return a[0], (hi[0] - lo[0]) / 2 / 1.959963984540054
for case in ("pension", "bonus"):
    df, y, d, x = CASES[case]
    attempt(case, "plr_linear", lambda: rl(df, y, d, x, LIN(), LIN))
    attempt(case, "plr_logit", lambda: rl(df, y, d, x, LIN(), LOGIT))
    attempt(case, "plr_rf", lambda: rl(df, y, d, x, RF(), RFC))

# Does the analytic interval of estimate_ate() cover? 200 draws, constant effect 1, linear confounding, linear learners.
from sklearn.linear_model import LogisticRegression as LR
import logging; logging.disable(logging.CRITICAL)
hit, est, ses = 0, [], []
for s in range(200):
    rng = np.random.default_rng(s); n = 1000; X = rng.normal(size=(n, 3)); p = 1 / (1 + np.exp(-0.5 * X[:, 0]))
    t = (rng.uniform(size=n) < p).astype(int); yy = t + X[:, 0] + rng.normal(size=n)
    a, lo, hi = BaseRRegressor(outcome_learner=LIN(), effect_learner=DummyRegressor(), random_state=s).estimate_ate(X, t, yy, p=p)
    est.append(a[0]); ses.append((hi[0] - lo[0]) / 3.92); hit += lo[0] <= 1 <= hi[0]
out("mc", "r_learner_coverage_of_95pct_interval", hit / 200); out("mc", "sd_of_estimates_vs_mean_reported_se", np.std(est), np.mean(ses))

# DR-learner with its default propensities, three random arms with no effect at all, ten seeds. Then the same with p given.
arm, SX, SY = np.arange(len(SIM)) % 3, SIM[X5].to_numpy(), SIM["y"].to_numpy()
for s in range(10):
    np.random.seed(s)
    a = BaseDRRegressor(LIN()).estimate_ate(SX, arm, SY, seed=s)[0]
    b = BaseDRRegressor(LIN()).estimate_ate(SX, arm, SY, p={1: np.full(len(SY), 0.5), 2: np.full(len(SY), 0.5)}, seed=s)[0]
    print(f"DR three arms, seed {s}: default propensities {a[0]:.3f} {a[1]:.3f}; p given {b[0]:.3f} {b[1]:.3f}", flush=True)
