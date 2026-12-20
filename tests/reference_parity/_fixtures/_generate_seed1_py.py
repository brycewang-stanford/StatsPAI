"""Seed-replication study ``seed1``, StatsPAI side (2026-12-20, round 2).

    python _generate_seed1_py.py [case ...]

Protocol, written before the study was run:

* fixed committed data; K = 20 runs per side, seeds 1000 + 100000 k with
  k = 101..120. The run lengths were chosen from a pilot of at most four runs
  per side on the seeds k = 201..204, which are not used here;
* compared, per quantity: the run-level posterior mean and posterior standard
  deviation;
* margins: posterior means within 0.1 posterior standard deviations (the
  reference's average), posterior standard deviations within 5 percent (log
  ratio within 0.05 in absolute value);
* decision: two one-sided tests at 5 percent with Welch degrees of freedom,
  the runs of a side being independent replicates. Every quantity has to pass;
* a failure is reported as a failure. Margins and seeds are not touched.

The models and priors are those of ``_generate_seed1_R.R`` and
``_generate_seed1_Stata.do``.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
K = 20
FIRST = int(os.environ.get("SEED1_FIRST", "101"))  # 201 for the pilot
RUNS = int(os.environ.get("SEED1_RUNS", str(K)))
OUT = Path(os.environ.get("SEED1_OUT", str(HERE)))
SEEDS = [1000 + 100000 * k for k in range(FIRST, FIRST + RUNS)]


def load(name):
    return pd.read_csv(HERE / f"{name}.csv", float_precision="round_trip")


# ------------------------------------------------------------ choice, mixture


def clogit(seed):
    """N(0, 100) priors, as bayesm's A = 0.01 I and Stata's normal(0, 100)."""
    fit = sp.bayes_clogit(
        load("bayes_choice_panel"),
        "choice",
        ["price", "feat"],
        chid="case",
        alt="brand",
        prior_var=100.0,
        draws=10000,
        burnin=1000,
        seed=seed,
    )
    return fit.draws


def mnprobit(seed):
    """beta ~ N(0, 100 I), Sigma ~ IW(5, 5 I), both on the unidentified
    parameters; what is compared is identified (over sigma_11)."""
    fit = sp.bayes_mnprobit(
        "choice ~ price + feat",
        load("bayes_choice_panel"),
        chid="case",
        alt="brand",
        prior_var=100.0,
        sigma_prior=(5, 5 * np.eye(2)),
        draws=40000,
        burnin=2000,
        seed=seed,
    )
    return fit.draws


POINTS = [[-1.0, 0.5], [1.5, 2.0], [0.0, 1.0], [2.0, 1.0]]


def mixture(seed):
    """Two components, weights Dirichlet(2, 2), Sigma_k ~ IW(8, 4 I),
    mu_k | Sigma_k ~ N(0, 4 Sigma_k). Label-free quantities only."""
    x = load("bayes_choice_mixture")
    fit = sp.bayes_mvn_mixture(
        x,
        components=2,
        alpha=2.0,
        prior_mean=[0.0, 0.0],
        mean_precision=0.25,
        scale_prior=(8, 4 * np.eye(2)),
        draws=6000,
        burnin=1000,
        seed=seed,
    )
    out = fit.draws[["mean(x1)", "mean(x2)", "var(x1)", "var(x2)", "cov(x1,x2)"]].copy()
    dens = np.exp(fit.log_lik(pd.DataFrame(POINTS, columns=x.columns)))
    for i in range(len(POINTS)):
        out[f"density[{i + 1}]"] = dens[:, i]
    return out


# ------------------------------------------------------------------- TVP-VAR

TVP_ROWS = 141
TVP_DATES = (1, 25, 50, 75, 100)
#: mean over 400 seeds of the simulated prior variance of a_21 that bvarsv
#: uses (written by _generate_seed1_R.R, case "tvp_va")
TVP_VA = "seed1_tvp_va.json"


def tvp_prior(Y):
    """The prior of ``bvarsv::bvar.sv.tvp(tau = 40, pQ = 40, pW = 10,
    pS = 1e6, k_Q = 0.05, k_S = 0.1, k_W = 0.1)`` in our parameters, as its
    output shows it (see the test module): least squares on rows 2 to 41 with
    variances divided by 40; W and the prior of the first volatility refer to
    log variances, four times those of our log standard deviations; the
    inverse-Wishart updates of Q and W add one degree of freedom more than
    there are increments, which is one more prior degree of freedom here."""
    y, X = Y[1:41], np.column_stack([Y[:40], np.ones(40)])
    XXi = np.linalg.inv(X.T @ X)
    B = XXi @ X.T @ y
    U = y - X @ B
    S = U.T @ U / 40
    VB = np.kron(S, XXi)
    a = -S[0, 1] / S[0, 0]
    sig = np.array([S[0, 0], S[1, 1] - S[0, 1] ** 2 / S[0, 0]]) ** 0.5
    VA = json.loads((HERE / TVP_VA).read_text(encoding="utf-8"))["va"]
    return {
        "b0": B.T.reshape(-1),
        "b0_var": 4.0 * VB,
        "a0": [a],
        "a0_var": [[4.0 * VA]],
        "logsig0": np.log(sig),
        "logsig0_var": np.eye(2) / 4.0,
        "Q_scale": 0.05**2 * 40 * VB,
        "Q_df": 41.0,
        "S_scale": [[0.1**2 * 1e6 * VA]],
        "S_df": [1e6],
        "W_scale": 0.1**2 * 10 * np.eye(2) / 4.0,
        "W_df": 11.0,
    }


def tvp(seed, draws=30000, burnin=3000):
    d = load("tvp_var_sv").iloc[:TVP_ROWS]
    fit = sp.tvp_var_sv(
        d,
        variables=["x", "z"],
        lags=1,
        training=41,
        prior=tvp_prior(d[["x", "z"]].to_numpy()),
        draws=draws // 5,
        burnin=burnin,
        thin=5,
        seed=seed,
    )
    t = [v - 1 for v in TVP_DATES]
    out = {}
    for j, v in enumerate(("x", "z")):
        for i in t:
            out[f"log_sd_{v}[{i + 1}]"] = fit.logsig_draws[:, i, j]
    for i in t:
        out[f"x_on_L1x[{i + 1}]"] = fit.coef_draws[:, i, 0, 0]
    for i in t:
        out[f"a21[{i + 1}]"] = fit.a_draws[:, i, 0]
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in out.items()})


# --------------------------------------------------------------------- trees


def bart(seed):
    """dbarts puts no lower bound on the size of a leaf: min_leaf = 1."""
    fit = sp.bart(
        "y ~ x1 + x2 + x3",
        load("seed1_bart"),
        n_trees=30,
        min_leaf=1,
        draws=20000,
        burnin=2000,
        seed=seed,
    )
    f = fit.predict_draws(load("seed1_bart_points"))
    out = {f"f[{i + 1}]": f[:, i] for i in range(f.shape[1])}
    return pd.DataFrame({**out, "sigma": fit.sigma.to_numpy()})


def tree(seed):
    """One tree and an error variance held at the residual variance of the
    linear fit: the posterior is known exactly (in the test module), and both
    sides are also held to it. The R side runs the case twice, "tree" without
    and "tree_change" with dbarts' change move; only "tree" is compared."""
    fit = sp.bart(
        "y ~ x1 + x2",
        load("seed1_tree"),
        n_trees=1,
        min_leaf=1,
        nu=1e9,
        draws=100000,
        burnin=1000,
        seed=seed,
    )
    grid = pd.DataFrame(
        [(i, j) for i in range(6) for j in range(3)], columns=["x1", "x2"]
    )
    f = fit.predict_draws(grid)
    out = {f"f[{i + 1}]": f[:, i] for i in range(18)}
    return pd.DataFrame({**out, "leaves": fit._state["leaves"]})


def causal_bart(seed):
    """The prior of bartCause / dbarts::bart2: no lower bound on the size of a
    leaf, 100 equally spaced cut points for every column."""
    d = load("bart_causal_data")
    fit = sp.bart_causal(
        d,
        "y",
        "z",
        ["x1", "x2", "x3"],
        method="bart",
        min_leaf=1,
        cut_grid="range",
        propensity="pi",
        draws=20000,
        burnin=2000,
        chains=1,
        seed=seed,
    )
    out = {"ate": fit.draws.to_numpy()}
    out.update({f"cate[{i + 1}]": fit.tau_draws[:, i] for i in range(5)})
    return pd.DataFrame(out)


# ------------------------------------------------------ stochastic volatility


def stochvol(seed, correct=True, draws=30000):
    y = load("stochvol_returns")["y"]
    fit = sp.stochvol(
        y,
        mu_prior=(0.0, 100.0),
        phi_prior=(5.0, 1.5),
        sigma_prior=1.0,
        correct_mixture=correct,
        draws=draws,
        burnin=2000,
        seed=seed,
    )
    out = fit.draws.copy()
    for t in (1, 500, 1000, 1500):
        out[f"h[{t}]"] = fit._extras["log_vol"][:, t - 1].astype(float)
    return out


def stochvol_default(seed):
    """Not part of the claim: the default sampler, which stops at the
    seven-normal approximation, against the same reference."""
    return stochvol(seed, correct=False, draws=20000)


CASES = {
    "clogit": clogit,
    "mnprobit": mnprobit,
    "mixture": mixture,
    "tvp": tvp,
    "bart": bart,
    "tree": tree,
    "causal_bart": causal_bart,
    "stochvol": stochvol,
    "stochvol_default": stochvol_default,
}


def main(cases):
    for case in cases:
        mean, sd = [], []
        for seed in SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                draws = CASES[case](seed)
            mean.append([float(v) for v in draws.mean()])
            sd.append([float(v) for v in draws.std(ddof=1)])
        out = {
            "versions": {"statspai": sp.__version__, "numpy": np.__version__},
            "seeds": SEEDS,
            "names": list(draws.columns),
            "mean": mean,
            "sd": sd,
        }
        (OUT / f"seed1_{case}_py.json").write_text(
            json.dumps(out, indent=1) + "\n", encoding="utf-8"
        )
        print(case, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CASES))
