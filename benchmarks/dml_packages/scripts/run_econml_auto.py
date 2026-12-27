"""Which learner does EconML's model_y='auto' / model_t='auto' pick? 401(k) data, LinearDML defaults, ten seeds, two folds each. Usage: run_econml_auto.py <data>"""
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "common.py")).read())
from econml.dml import LinearDML
Y, D, X = PEN["net_tfa"].to_numpy(), PEN["e401"].to_numpy().astype(int), PEN[XP].to_numpy()
def name(m):
    m = getattr(m, "best_model", getattr(m, "_model", m)); m = getattr(m, "_model", m)
    m = m.steps[-1][1] if hasattr(m, "steps") else m
    return type(getattr(m, "best_estimator_", m)).__name__
for k in range(10):
    np.random.seed(k); m = LinearDML(discrete_treatment=True, random_state=k).fit(Y, D, X=None, W=X)
    print(f"AUTO seed {k} estimate {np.ravel(m.intercept_)[0]:.6g} outcome {[name(v) for v in m.models_y[0]]} treatment {[name(v) for v in m.models_t[0]]}", flush=True)
