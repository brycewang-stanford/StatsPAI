"""CausalPy on Senate. Bayesian linear model, and the scikit-learn OLS back end for the same formula."""
import sys, time, warnings, logging
import arviz as az, causalpy as cp, numpy as np, pandas as pd
from importlib.metadata import version
from sklearn.linear_model import LinearRegression
def main():
    d = pd.read_csv(sys.argv[1] + "/senate.csv").dropna().reset_index(drop=True)
    d["treated"] = d["x"] >= 0
    print("CausalPy", version("causalpy"), "pymc", version("pymc"))
    F = "y ~ 1 + x + treated + x:treated"
    for lab, kw in (("bandwidth = 17.75", dict(bandwidth=17.75)), ("default bandwidth (all data)", {})):
        o = cp.RegressionDiscontinuity(d, formula=F, running_variable_name="x", model=LinearRegression(), treatment_threshold=0.0, **kw)
        print("OLS,", lab, "->", np.ravel(o.discontinuity_at_threshold))
        b = cp.RegressionDiscontinuity(d, formula=F, running_variable_name="x", treatment_threshold=0.0,
            model=cp.pymc_models.LinearRegression(sample_kwargs=dict(random_seed=1, progressbar=False, chains=2, cores=2)), **kw)
        v = np.ravel(b.discontinuity_at_threshold); q = np.quantile(v, [0.025, 0.975])
        print("PyMC,", lab, "-> mean", v.mean(), "sd", v.std(ddof=1), "95% interval", q, "draws", v.size)
if __name__ == "__main__":
    main()
