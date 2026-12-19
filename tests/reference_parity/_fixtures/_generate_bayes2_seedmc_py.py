"""Seed-replication study, StatsPAI side (parity round 2026-12-20, package
bayes2). K = 20 chains per model on the committed data, seeds 1e5 apart;
posterior mean and sd of every parameter per chain. The models and priors
are those of ``_generate_bayes2_seedmc_R.R`` (bayesm) and
``_generate_bayes2_seedmc_Stata.do`` (bayesmh).

    STATSPAI_SKIP_RUST=1 python _generate_bayes2_seedmc_py.py

BAYES2_WORKERS=n runs n chains at a time (the committed fixture was made
with 10); the result does not depend on it.
"""

import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
K, DRAWS, BURN = 20, 10000, 1000
SEEDS = [100000 * k + 7 for k in range(1, K + 1)]


def fit_sur(d, seed, draws=DRAWS, burnin=BURN):
    return sp.bayes_sur(
        ["y ~ w + z1", "d ~ w + z2"],
        d,
        prior_var=100.0,
        sigma_prior=(5, 5.0 * np.eye(2)),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_iv(d, seed, draws=DRAWS, burnin=BURN):
    return sp.bayes_ivreg(
        "y ~ w + (d ~ z1 + z2)",
        d,
        prior_var=100.0,
        first_stage_prior_var=100.0,
        sigma_prior=(3, 1.0),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def fit_hlm(g, seed, draws=DRAWS, burnin=BURN):
    return sp.bayes_mixed(
        "y ~ x",
        g,
        group="g",
        random=["x"],
        unit_regressors=["z"],
        error_variance="group",
        re_prior=(5, 1.0),
        delta_prior=(0, 0.01),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


def logit_logpost(theta, d):
    """Log posterior of a logit with N(0, 100) priors, written out."""
    eta = theta[0] + theta[1] * d["x1"].to_numpy() + theta[2] * d["x2"].to_numpy()
    b = d["b"].to_numpy()
    return float(np.sum(b * eta - np.logaddexp(0.0, eta)) - 0.5 * theta @ theta / 100.0)


def fit_custom(s, seed, draws=2 * DRAWS, burnin=2500):
    return sp.bayes_custom(
        logit_logpost,
        {"_cons": 0.0, "x1": 0.0, "x2": 0.0},
        data=s,
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


NL_PRIORS = {
    "a": "normal(0, var=100)",
    "b": "normal(0, var=100)",
    "g": "uniform(0.5, 1)",
    "sigma2": "invgamma(2, 0.05)",
}


def fit_nl(s, seed, draws=2 * DRAWS, burnin=2500):
    return sp.bayes_nl(
        "size ~ {a} - {b} * {g}^age",
        s,
        priors=NL_PRIORS,
        draws=draws,
        burnin=burnin,
        seed=seed,
    )


CASES = {
    "sur": (fit_sur, "iv"),
    "iv": (fit_iv, "iv"),
    "hlm": (fit_hlm, "groups"),
    "custom": (fit_custom, "seedmc"),
    "nl": (fit_nl, "seedmc"),
}


def load(which):
    name = (
        "bayes2_seedmc_data.csv" if which == "seedmc" else f"bayes_choice_{which}.csv"
    )
    return pd.read_csv(HERE / name)


def one(task):
    case, seed = task
    warnings.simplefilter("ignore")
    fit, which = CASES[case]
    f = fit(load(which), seed)
    return (
        case,
        seed,
        list(f.draws.columns),
        [float(v) for v in f.draws.mean()],
        [float(v) for v in f.draws.std(ddof=1)],
    )


def main():
    # every (model, seed) chain is its own process: the result of a chain
    # depends on its seed only
    tasks = [(case, seed) for case in CASES for seed in SEEDS]
    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("BAYES2_WORKERS", "1"))
    ) as pool:
        done = {(c, s): (n, m, v) for c, s, n, m, v in pool.map(one, tasks)}
    out = {
        "versions": {"statspai": sp.__version__, "numpy": np.__version__},
        "design": {"K": K, "seeds": SEEDS},
    }
    for case in CASES:
        out[case] = {
            "names": done[(case, SEEDS[0])][0],
            "mean": [done[(case, s)][1] for s in SEEDS],
            "sd": [done[(case, s)][2] for s in SEEDS],
        }
    (HERE / "bayes2_seedmc_py.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
