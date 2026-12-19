"""Third Bayesian seed-replication round, StatsPAI side (parity round
2026-12-20, package blocked).

    STATSPAI_SKIP_RUST=1 python _generate_bayes3_seedmc_py.py [case ...]

Protocol, written before either side was run on these data:

* fixed committed data (``_generate_bayes3_seedmc_data.py``); K = 20 runs per
  side, seeds 1000 + 100000 k, k = 1..20;
* compared, per parameter: the run-level posterior mean and the run-level
  posterior standard deviation;
* margins: posterior means within 0.1 posterior standard deviations (the
  reference's average), log ratio of the posterior standard deviations within
  0.1 in absolute value;
* decision: two one-sided tests at 5 percent, Welch degrees of freedom, the
  runs of a side being independent replicates. Every parameter has to pass;
* global scale parameters whose posterior has a heavy right tail (the lasso
  penalty ``lam`` and the horseshoe ``tau``) are compared in logs;
* where the posterior has few enough dimensions, each side is also compared
  with the exact posterior by quadrature (in the test), with the same margins;
* a failure is investigated (longer chains, quadrature), the margins and the
  number of seeds are not touched.

The models and priors are those of ``_generate_bayes3_seedmc_R.R`` and
``_generate_bayes3_seedmc_Stata.do``.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
K = 20
SEEDS = [1000 + 100000 * k for k in range(1, K + 1)]


def load(name):
    return pd.read_csv(HERE / f"bayes3_{name}.csv", float_precision="round_trip")


def fit_ucm(seed, draws=20000, burnin=2000):
    """bsts: SdPrior(g, nu) is sigma^2 ~ IG(nu / 2, nu g^2 / 2)."""
    y = load("local_level")["y"].to_numpy()
    return sp.bayes_ucm(
        y,
        variance_prior={"irregular": ("invgamma", 2, 2), "trend": ("invgamma", 2, 0.5)},
        initial_prior=(3.0, 1e4),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_cox(seed, draws=20000, burnin=2500):
    return sp.bayes_cox(
        "Surv(time, died) ~ x + z",
        load("survival"),
        baseline="piecewise",
        cuts=[0.4, 1.0],
        baseline_prior=(2.0, 2.0),
        prior_var=100.0,
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_lasso(seed, draws=10000, burnin=1000):
    return sp.bayes_shrink(
        "y ~ a + b + c + d",
        load("regression"),
        prior="lasso",
        lam_prior=(2.0, 0.1),
        sigma2_prior=(4.0, 4.0),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_horseshoe(seed, draws=20000, burnin=2000):
    """bayesreg: p(sigma^2) = 1 / sigma^2, unit-norm regressors."""
    d = load("regression")
    return sp.bayes_shrink(
        "y ~ a + b + c + d",
        d,
        prior="horseshoe",
        global_scale=HS_SCALE(len(d)),
        sigma2_prior=(1e-8, 1e-8),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def HS_SCALE(n):
    """tau of bayesreg, half-Cauchy(0, 1) for regressors of unit norm, on our
    scale of unit standard deviation."""
    return 1.0 / np.sqrt(n - 1.0)


def fit_mixture(seed, draws=10000, burnin=1000):
    return sp.bayes_mixture(
        "y ~ 1",
        load("mixture"),
        components=2,
        alpha=2.0,
        prior_mean=0.0,
        prior_scale=20.0,
        sigma2_prior=(4.0, 4.0),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_methods(seed, draws=20000, burnin=2000):
    return sp.bayes_method_comparison(
        load("methods"),
        "old",
        "new",
        id="id",
        prior_var=(100.0, 4.0),
        true_prior=(0.0, 100.0),
        variance_prior=(2.0, 1.0),
        sigma_prior=(4.0, 1.0),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_strata_binary(seed, draws=10000, burnin=2000):
    return sp.bayes_principal_strat(
        load("strata"),
        "b",
        "w",
        "z",
        covariates=["x"],
        outcome="binary",
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_strata_normal(seed, draws=10000, burnin=2000):
    return sp.bayes_principal_strat(
        load("strata"),
        "y",
        "w",
        "z",
        covariates=["x"],
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_synth(seed, draws=2000, tune=1000):
    return sp.bayes_synth(
        load("panel"),
        outcome="y",
        unit="unit",
        time="time",
        treated_unit="TR",
        treatment_time=20,
        prior_noise=1.0,
        draws=draws,
        tune=tune,
        chains=2,
        random_state=seed,
    )


CASES = {
    "ucm": fit_ucm,
    "cox": fit_cox,
    "lasso": fit_lasso,
    "horseshoe": fit_horseshoe,
    "mixture": fit_mixture,
    "methods": fit_methods,
    "strata_binary": fit_strata_binary,
    "strata_normal": fit_strata_normal,
    "synth": fit_synth,
}


def summarise(case, fit):
    """Names, posterior means and posterior sds of what is compared; nan
    where the function reports no standard deviation."""
    if case == "synth":
        post = fit.trace.posterior
        cols = {"att": post["att"].values.ravel(), "sigma": post["sigma"].values}
        w = post["w"].values.reshape(-1, 3)
        cols.update({f"w{j + 1}": w[:, j] for j in range(3)})
        draws = pd.DataFrame({k: np.ravel(v) for k, v in cols.items()})
        # the reported numbers, not a recomputation
        assert abs(draws["att"].mean() - fit.posterior_mean) < 1e-9
    else:
        draws = fit.draws.copy()
    for nm in ("lam", "tau"):
        if nm in draws:
            draws[f"log({nm})"] = np.log(draws.pop(nm))
    draws = draws.drop(columns=["n_clusters"], errors="ignore")
    names = list(draws.columns)
    mean, sd = list(draws.mean()), list(draws.std(ddof=1))
    if case == "ucm":
        # smoothed level at three dates (draws of the states are not kept)
        for t in (20, 60, 120):
            names.append(f"level[{t}]")
            mean.append(fit.states["trend"].iloc[t - 1])
            sd.append(np.nan)
    if case == "cox":
        base = fit.baseline_hazard(draws=len(draws), seed=0)
        for j, v in enumerate(base["mean"]):
            names.append(f"h{j + 1}")
            mean.append(v)
            sd.append(np.nan)
    return names, [float(v) for v in mean], [float(v) for v in sd]


def main(cases):
    for case in cases:
        rows = []
        for seed in SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rows.append(summarise(case, CASES[case](seed)))
        out = {
            "versions": {"statspai": sp.__version__, "numpy": np.__version__},
            "design": {"K": K, "seeds": SEEDS},
            "names": rows[0][0],
            "mean": [r[1] for r in rows],
            "sd": [[None if np.isnan(v) else v for v in r[2]] for r in rows],
        }
        (HERE / f"bayes3_{case}_py.json").write_text(
            json.dumps(out, indent=1) + "\n", encoding="utf-8"
        )
        print(case, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CASES))
