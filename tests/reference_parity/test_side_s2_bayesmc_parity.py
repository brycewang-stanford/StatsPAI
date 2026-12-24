"""Bayesian samplers against their second program (2026-12-24, line s2).

Status ``stochastic``: both sides are Markov chains, so what is tested is the
equivalence of the posteriors they sample, not a difference in digits. The
protocol is that of ``test_bayescomp_seed_equivalence.py``: twenty runs a side
on committed data; the run-level posterior means within 0.1 posterior standard
deviations and the run-level posterior sds within 5 percent of each other, by
two one-sided 5 percent Welch tests, for every parameter. The
margins were fixed before the runs.

* Stata side (``_generate_side_s2_bayesmc_Stata.do``, ``_ppc_Stata.do``):
  official bayesmh with the model written out;
* R side (``_generate_side_s2_bayesmc_R.R``): rstan programs written from the
  docstrings, and MCMCpack::MCMCmetrop1R for ``bayes_custom``;
* StatsPAI side: the fixtures of the earlier studies, and
  ``_generate_side_s2_bayesmc_py.py`` for models that had none.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
MARGIN_MEAN, MARGIN_LOG_SD, MARGIN_P = 0.1, 0.05, 0.01


def _wide(name):
    d = pd.read_csv(FIX / name, skipinitialspace=True, na_values=["."])
    d["name"] = d["name"].str.replace(";", ",")
    assert d["seed"].nunique() == 20
    w = d.pivot(index="seed", columns="name", values=["mean", "sd"]).astype(float)
    return w["mean"], w["sd"]


def _json(name, *path):
    d = json.loads((FIX / name).read_text(encoding="utf-8"))
    for k in path:
        d = d[k]
    if isinstance(d, list):  # one estimand per run
        return tuple(
            pd.DataFrame({"effect": [r[k] for r in d]}) for k in ("mean", "sd")
        )
    return tuple(
        pd.DataFrame(d[k], columns=d["names"], dtype=float) for k in ("mean", "sd")
    )


OURS = {
    "iv": ("bayescomp_iv_py.json",),
    "hte": ("bayescomp_hte_py.json",),
    "did": ("bayescomp_did_py.json",),
    "fuzzy": ("bayescomp_fuzzy_py.json",),
    "mte": ("bayescomp_mte_py.json",),
    "ppc": ("bayescomp_ppc_py.json",),
    "sur": ("bayes2_seedmc_py.json", "sur"),
    "ivreg": ("bayes2_seedmc_py.json", "iv"),
    "mvp": ("bayes2_seedmc2_py.json", "mvp"),
    "methods": ("bayes3_methods_py.json",),
    "rd": ("bayes1_seed_py.json", "rd"),
    "its": ("bayes1_seed_py.json", "its"),
    "nl": ("bayes2_seedmc_py.json", "nl"),
    "custom": ("bayes2_seedmc_py.json", "custom"),
    "cox": ("bayes3_cox_py.json",),
}


# Every file of the study, by name: tests/test_evidence_tracks.py asks who
# reads each committed fixture.
FILES = (
    "side_s2_bayesmc_cox_R.csv",
    "side_s2_bayesmc_custom_R.csv",
    "side_s2_bayesmc_did_Stata.csv",
    "side_s2_bayesmc_fuzzy_Stata.csv",
    "side_s2_bayesmc_heckman_R.csv",
    "side_s2_bayesmc_heckman_py.csv",
    "side_s2_bayesmc_hte_Stata.csv",
    "side_s2_bayesmc_its_R.csv",
    "side_s2_bayesmc_iv_Stata.csv",
    "side_s2_bayesmc_ivreg_Stata.csv",
    "side_s2_bayesmc_methods_Stata.csv",
    "side_s2_bayesmc_mte_Stata.csv",
    "side_s2_bayesmc_mvn_R.csv",
    "side_s2_bayesmc_mvn_py.csv",
    "side_s2_bayesmc_mvp_Stata.csv",
    "side_s2_bayesmc_nl_R.csv",
    "side_s2_bayesmc_ordered_R.csv",
    "side_s2_bayesmc_ordered_normal_R.csv",
    "side_s2_bayesmc_ordered_normal_py.csv",
    "side_s2_bayesmc_ordered_py.csv",
    "side_s2_bayesmc_ppc_Stata.csv",
    "side_s2_bayesmc_rd_R.csv",
    "side_s2_bayesmc_recurrent_R.csv",
    "side_s2_bayesmc_recurrent_py.csv",
    "side_s2_bayesmc_sur_Stata.csv",
)


def _named(name):
    assert name in FILES, name
    return _wide(name)


def _pair(case, program):
    ref = _named(f"side_s2_bayesmc_{case}_{program}.csv")
    if case in OURS:
        ours = _json(*OURS[case])
    else:
        ours = _named(f"side_s2_bayesmc_{case}_py.csv")
    if case in ("rd", "its"):
        ref = tuple(r.set_axis(["effect"], axis=1) for r in ref)
    assert set(ref[0]) == set(ours[0])
    assert all(len(x) == 20 for x in (*ref, *ours))
    names = list(ref[0])
    return (*(x[names] for x in ours), *ref)


def _upper(a, b):
    """Upper 95 percent bound of ``|mean(a) - mean(b)|`` (Welch)."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


def _equivalent(case, program):
    our_mean, our_sd, ref_mean, ref_sd = _pair(case, program)
    upper = _upper(our_mean, ref_mean) / ref_sd.mean()
    assert upper.max() < MARGIN_MEAN, upper.round(4).to_dict()
    # the committed cox runs kept no sd of the three hazard levels
    assert list(our_sd.columns[our_sd.isna().any()]) == (
        ["h1", "h2", "h3"] if case == "cox" else []
    )
    upper = _upper(np.log(our_sd), np.log(ref_sd)).dropna()
    assert upper.max() < MARGIN_LOG_SD, upper.round(4).to_dict()


@pytest.mark.parametrize(
    "case", ["iv", "hte", "did", "fuzzy", "mte", "sur", "ivreg", "mvp", "methods"]
)
def test_posterior_equals_bayesmh(case):
    _equivalent(case, "Stata")


@pytest.mark.parametrize(
    "case",
    ["rd", "its", "nl", "custom", "cox", "mvn", "heckman", "recurrent", "ordered"]
    + ["ordered_normal"],
)
def test_posterior_equals_r(case):
    _equivalent(case, "R")


def test_mixlogit_equals_bayesmixedlogit():
    """Twenty runs of the SSC command, whose priors cannot be changed; our
    ``mean_precision`` and ``scale_prior`` are set to those priors."""
    ref_mean, ref_sd = _wide("side_s2_mixlogit_Stata.csv")
    our_mean, our_sd = _wide("side_s2_bayesmc_mixlogit_py.csv")
    assert set(ref_mean) == set(our_mean) and len(our_mean.columns) == 5
    upper = _upper(our_mean, ref_mean) / ref_sd.mean()
    assert upper.max() < MARGIN_MEAN, upper.round(4).to_dict()
    upper = _upper(np.log(our_sd), np.log(ref_sd))
    assert upper.max() < MARGIN_LOG_SD, upper.round(4).to_dict()


def test_ppc_bayespredict():
    """Mean and sd of the replicated statistic, and the predictive p-value
    P(T(y_rep) >= T(y)) within 0.01."""
    our_mean, our_sd, ref_mean, ref_sd = _pair("ppc", "Stata")
    p = [c for c in ref_mean if c.startswith("p(")]
    rep = [c for c in ref_mean if c not in p]
    assert (len(p), len(rep)) == (7, 7)
    upper = _upper(our_mean[p], ref_mean[p])
    assert upper.max() < MARGIN_P, upper.round(4).to_dict()
    upper = _upper(our_mean[rep], ref_mean[rep]) / ref_sd[rep].mean()
    assert upper.max() < MARGIN_MEAN, upper.round(4).to_dict()
    upper = _upper(np.log(our_sd[rep]), np.log(ref_sd[rep]))
    assert upper.max() < MARGIN_LOG_SD, upper.round(4).to_dict()


# ---------------------------------------------------------------- live chains
def _generator(name):
    spec = importlib.util.spec_from_file_location(name, FIX / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _live(case, program, mean, sd, ess):
    """A short chain of today's code: means within five Monte Carlo standard
    errors plus the margin, sds within 5 / sqrt(2 ess) plus the margin."""
    ref_mean, ref_sd = (x.mean() for x in _pair(case, program)[2:])
    names = list(ref_mean.index)
    z = (mean[names] - ref_mean).abs() / ref_sd
    assert (z < 5 / np.sqrt(ess[names]) + MARGIN_MEAN).all(), z.round(3).to_dict()
    r = np.log(sd[names] / ref_sd).abs()
    assert (r < 5 / np.sqrt(2 * ess[names]) + MARGIN_LOG_SD).all(), r.round(3).to_dict()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", ["mvn", "heckman", "recurrent", "ordered"])
def test_live_chain_r(case):
    d = _generator("_generate_side_s2_bayesmc_py").CASES[case](5, draws=2500)
    _live(case, "R", d.mean(), d.std(ddof=1), sp.mcmc_ess(d))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", ["sur", "iv", "custom", "nl"])
def test_live_chain_of_the_gibbs_and_metropolis_samplers(case):
    gen = _generator("_generate_bayes2_seedmc_py")
    fit, which = gen.CASES[case]
    d = fit(gen.load(which), 5, draws=3000).draws
    key, program = {"iv": ("ivreg", "Stata"), "sur": ("sur", "Stata")}.get(
        case, (case, "R")
    )
    _live(key, program, d.mean(), d.std(ddof=1), sp.mcmc_ess(d))
