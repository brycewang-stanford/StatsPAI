"""CausalPy's Bayesian synthetic difference-in-differences on the Proposition 99 panel. Usage: run_causalpy_sdid.py <data>"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
import causalpy as cp
d = pd.read_csv(os.path.join(sys.argv[1], "smoking.csv")); Y = d.pivot(index="year", columns="state", values="cigsale")
k = dict(tune=1000, draws=1000, chains=2, cores=1, random_seed=1, progressbar=False)
r = cp.SyntheticDifferenceInDifferences(Y, 1989, control_units=[c for c in Y if c != "California"], treated_units=["California"],
                                        model=cp.pymc_models.SyntheticDifferenceInDifferencesWeightFitter(sample_kwargs=k))
t = np.ravel(np.asarray(r.tau_posterior, float)); lo, hi = np.quantile(t, [.025, .975])
print(f"SDID CausalPy {cp.__version__} | SyntheticDifferenceInDifferences | posterior mean {t.mean():.4f} sd {t.std():.4f} central 95% [{lo:.3f}, {hi:.3f}] draws {t.size}")
