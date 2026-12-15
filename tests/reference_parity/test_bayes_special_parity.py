"""``sp.bayes_mvn``, ``sp.bayes_heckman`` and ``sp.bayes_recurrent`` against
Stata 18 (``bayesmh`` and the ``bayes:`` prefix) under the same priors,
and ``sp.bayes_apc`` against R-INLA.

Generators: ``_generate_bayes_special_stata.do`` and
``_generate_bayes_apc.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

F = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def stata():
    out = pd.read_csv(F / "bayes_special_stata.csv", skipinitialspace=True)
    return out.set_index(["model", "parameter"])


def check(fit, ref, names):
    """Means within four combined Monte Carlo errors. The standard deviations
    are estimates from chains of a few hundred to a few thousand effective
    draws on either side: 15% is three to four of their errors."""
    for theirs, ours in names.items():
        r, t = ref.loc[theirs], fit.table.loc[ours]
        err = np.hypot(r["mcse"], t["mcse"])
        assert abs(t["mean"] - r["mean"]) < 4 * err, (theirs, t["mean"], r["mean"])
        assert t["sd"] == pytest.approx(r["sd"], rel=0.15), theirs


def test_repeated_measures_unstructured_covariance(stata):
    wide = pd.read_csv(F / "bayes_mvn_data.csv")
    d = wide.melt(["id", "x"], ["y1", "y2", "y3"], "k", "y")
    d["t"] = d["k"].str[1].astype(int) - 1
    fit = sp.bayes_mvn(
        "y ~ t + x",
        d,
        id="id",
        time="t",
        prior_var=4.0,
        sigma_prior=(6, np.array([[1, 0.3, 0.2], [0.3, 2, 0.5], [0.2, 0.5, 1.5]])),
        draws=4000,
        burnin=200,
        seed=1,
    )
    names = {"Intercept": "Intercept", "t": "t", "x": "x"}
    for i in range(3):
        for j in range(i, 3):
            names[f"S{i + 1}{j + 1}"] = f"Sigma[{i},{j}]"
    check(fit, stata.loc["mvn"], names)


def test_sample_selection(stata):
    fit = sp.bayes_heckman(
        "y ~ x",
        pd.read_csv(F / "bayes_heckman_data.csv"),
        select="s ~ x + z",
        prior_var=100.0,
        select_prior_var=100.0,
        sigma_prior=(2.0, 1.0),
        draws=6000,
        burnin=500,
        seed=1,
    )
    names = ["Intercept", "x", "select:Intercept", "select:x", "select:z"]
    check(fit, stata.loc["heckman"], {k: k for k in [*names, "sigma", "rho"]})


def test_recurrent_events_gap_times(stata):
    fit = sp.bayes_recurrent(
        "stop + event ~ x",
        pd.read_csv(F / "bayes_recurrent_data.csv"),
        id="id",
        entry="start",
        prior_var=10.0,
        shape_prior=(2, 1),
        frailty_prior=("gamma", 2, 0.5),
        draws=5000,
        burnin=500,
        seed=1,
    )
    check(
        fit, stata.loc["gap"], {k: k for k in ["Intercept", "x", "shape", "sd:frailty"]}
    )


def test_age_period_cohort_against_inla():
    ref = json.loads((F / "bayes_apc_R.json").read_text(encoding="utf-8"))
    r = np.vstack([ref[k] for k in ("age", "period", "cohort")])
    fit = sp.bayes_apc(
        pd.DataFrame(ref["data"]),
        "y",
        "a",
        "p",
        exposure="n",
        smooth_prior=("gamma", 1, 0.05),
        draws=5000,
        burnin=500,
        seed=5,
    )
    t = fit.table.iloc[: len(r)]
    # R-INLA is itself an approximation: its means are up to 0.04 posterior
    # sds from a chain of 60,000 draws, its sds up to 1.4%
    gap = np.abs(t["mean"].to_numpy() - r[:, 0])
    assert (gap < 4 * t["mcse"].to_numpy() + 0.04 * r[:, 1]).all()
    assert t["sd"].to_numpy() == pytest.approx(r[:, 1], rel=0.2)
