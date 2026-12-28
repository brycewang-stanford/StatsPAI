"""StatsPAI side of the samplers whose twenty runs were not in the repository
yet (2026-12-24, line s2). Seeds 1000 + 100000 k; the models and priors are
those of ``_generate_side_s2_bayesmc_R.R`` and, for ``mixlogit``,
``_generate_side_s2_mixlogit_Stata.do``. Protocol, written before the runs:
that of ``_generate_bayescomp_py.py`` (posterior means within 0.1 posterior
standard deviations, sds within 5 percent, two one-sided 5 percent Welch
tests on the run-level moments, every parameter has to pass).

    STATSPAI_SKIP_RUST=1 python _generate_side_s2_bayesmc_py.py [case ...]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).parent
SEEDS = [1000 + 100000 * k for k in range(1, 21)]
SCALE = np.array([[1, 0.3, 0.2], [0.3, 2, 0.5], [0.2, 0.5, 1.5]])


def fit_mvn(seed, draws=10000, burnin=500):
    d = pd.read_csv(HERE / "bayes_mvn_data.csv")
    d = d.melt(["id", "x"], ["y1", "y2", "y3"], "k", "y")
    d["t"] = d["k"].str[1].astype(int) - 1
    fit = sp.bayes_mvn(
        "y ~ t + x",
        d,
        id="id",
        time="t",
        prior_var=4.0,
        sigma_prior=(6, SCALE),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )
    pairs = [(i, j) for i in range(3) for j in range(i, 3)]
    names = {f"Sigma[{i},{j}]": f"S{i}{j}" for i, j in pairs}
    return fit.draws[["Intercept", "t", "x", *names]].rename(columns=names)


def fit_heckman(seed, draws=12000, burnin=1000):
    fit = sp.bayes_heckman(
        "y ~ x",
        pd.read_csv(HERE / "bayes_heckman_data.csv"),
        select="s ~ x + z",
        prior_var=100.0,
        select_prior_var=100.0,
        sigma_prior=(2.0, 1.0),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )
    names = ["Intercept", "x", "select:Intercept", "select:x", "select:z"]
    return fit.draws[[*names, "sigma", "rho"]]


def fit_recurrent(seed, draws=10000, burnin=1000):
    fit = sp.bayes_recurrent(
        "stop + event ~ x",
        pd.read_csv(HERE / "bayes_recurrent_data.csv"),
        id="id",
        entry="start",
        prior_var=10.0,
        shape_prior=(2, 1),
        frailty_prior=("gamma", 2, 0.5),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )
    return fit.draws[["Intercept", "x", "shape", "sd:frailty"]]


def fit_ordered(seed, outcome="ordered", draws=10000, burnin=1000):
    y = "yo" if outcome == "ordered" else "ys"
    # an ordered outcome has no error variance
    scale = {} if outcome == "ordered" else {"sigma2_prior": (4.0, 2.0)}
    fit = sp.bayes_ordered_treatment(
        f"{y} ~ x",
        "d ~ x + z",
        pd.read_csv(HERE / "bayes_extensions_data.csv"),
        outcome_model=outcome,
        draws=draws,
        burnin=burnin,
        seed=seed,
        **scale,
    )
    return fit.draws


def fit_ordered_normal(seed, **kw):
    return fit_ordered(seed, "normal", **kw)


def fit_mixlogit(seed, draws=20000, burnin=2000):
    """The posterior of Stata's bayesmixedlogit, whose priors are fixed: a flat
    mean and an inverse Wishart covariance with K = 2 degrees of freedom and
    scale K I. Our normal prior of the mean depends on the covariance and adds
    one degree of freedom, hence 1 + 1e-6 here (1 itself is refused)."""
    fit = sp.bayes_mixlogit(
        pd.read_csv(HERE / "dec22_mixlogit.csv"),
        "choice",
        "case",
        x_random=["price", "feat"],
        alt="alt",
        panel_id="person",
        mean_precision=1e-8,
        scale_prior=(1 + 1e-6, 2.0 * np.eye(2)),
        draws=draws,
        burnin=burnin,
        seed=seed,
    )
    d = fit.draws
    cov = d["corr(price,feat)"] * d["sd_price"] * d["sd_feat"]
    return pd.DataFrame(
        {
            "price": d["mean_price"],
            "feat": d["mean_feat"],
            "var_price": d["sd_price"] ** 2,
            "cov_pricefeat": cov,
            "var_feat": d["sd_feat"] ** 2,
        }
    )


CASES = {
    "mvn": fit_mvn,
    "heckman": fit_heckman,
    "recurrent": fit_recurrent,
    "ordered": fit_ordered,
    "ordered_normal": fit_ordered_normal,
    "mixlogit": fit_mixlogit,
}


def main() -> None:
    warnings.simplefilter("ignore")
    for case in sys.argv[1:] or CASES:
        rows = ["seed,name,mean,sd"]
        for seed in SEEDS:
            d = CASES[case](seed)
            for c in d:
                rows.append(f"{seed},{c},{d[c].mean():.17g},{d[c].std(ddof=1):.17g}")
        name = HERE / f"side_s2_bayesmc_{case}_py.csv"
        name.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(case, "done", flush=True)


if __name__ == "__main__":
    main()
