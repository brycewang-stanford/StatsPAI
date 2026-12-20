"""Seed-replicated equivalence of seven samplers with an R or Stata
implementation of the same posterior (parity round 2026-12-20b, line seed1).
Evidence grade T3: equivalence, not parity, no digit is pinned.

* ``sp.bayes_clogit``: ``bayesm::rmnlIndepMetrop`` and Stata ``bayes: clogit``
* ``sp.bayes_mnprobit``: ``bayesm::rmnpGibbs`` on the identified parameters
* ``sp.bayes_mvn_mixture``: ``bayesm::rnmixGibbs`` on label-free functionals
* ``sp.tvp_var_sv``: ``bvarsv::bvar.sv.tvp`` with matched priors (below)
* ``sp.bart``: ``dbarts::bart``, ``min_leaf=1`` (below)
* ``sp.bart_causal(method='bart')``: ``bartCause::bartc`` (``dbarts::bart2``
  response surface), ``min_leaf=1, cut_grid='range'``
* ``sp.stochvol(correct_mixture=True)``: ``stochvol::svsample`` with
  ``correct_model_misspecification = TRUE``

Protocol (``_fixtures/_generate_seed1_py.py``, written before the study was
run): 20 runs per side, seeds 1000 + 100000 k, k = 101..120; posterior means
within 0.1 posterior standard deviations and log ratios of posterior standard
deviations within 0.05, every quantity, by two one-sided tests at 5 percent
with Welch degrees of freedom.

What had to be matched, found by running the references as black boxes:

``bvarsv`` 1.1. The same prior constants are a different prior in the two
packages. Its W and the prior of the first volatility refer to log variances
(ours, as in Primiceri (2005), to log standard deviations: four times smaller
in variance for the same constant); its training regression has one row more
and divides by the number of rows; its updates of Q and W count one degree of
freedom more than there are increments; the prior variance of a_21 is
simulated anew in every call. ``tvp_prior`` in the generator writes that
prior in our parameters. Its draw of S reacts to the first increment of a_21
only, so S is held at its prior value here by ``pS = 1e6`` on both sides.

``dbarts`` 0.9.34. No lower bound on the size of a leaf, while ``sp.bart``
defaults to ``min_leaf=5``; the bound truncates the tree prior, so it is part
of the model. Its change move does not keep the tree posterior invariant when
the regressors have different numbers of cut points
(``test_single_tree_...``), and is switched off.

``stochvol`` 3.2.9. Both packages approximate the log chi-square error by a
normal mixture unless told otherwise, and by different ones. The claim is
about the corrected samplers. The default ``sp.stochvol`` is compared with
the corrected reference in ``test_default_stochvol_bias_is_bounded``.
"""

from __future__ import annotations

import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DELTA_MEAN = 0.1  # posterior standard deviations
DELTA_LOG_SD = 0.05
K = 20
# case: (StatsPAI runs, reference runs)
RUNS = {
    "clogit": ("seed1_clogit_py.json", "seed1_clogit_R.json"),
    "clogit_stata": ("seed1_clogit_py.json", "seed1_clogit_Stata.csv"),
    "mnprobit": ("seed1_mnprobit_py.json", "seed1_mnprobit_R.json"),
    "mixture": ("seed1_mixture_py.json", "seed1_mixture_R.json"),
    "tvp": ("seed1_tvp_py.json", "seed1_tvp_R.json"),
    "bart": ("seed1_bart_py.json", "seed1_bart_R.json"),
    "tree": ("seed1_tree_py.json", "seed1_tree_R.json"),
    "causal_bart": ("seed1_causal_bart_py.json", "seed1_causal_bart_R.json"),
    "stochvol": ("seed1_stochvol_py.json", "seed1_stochvol_R.json"),
}
OTHER = {
    "tree_change": "seed1_tree_change_R.json",
    "stochvol_default": "seed1_stochvol_default_py.json",
}
STATA_NAMES = {"b2": "2:Intercept", "b3": "3:Intercept"}

pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.AssumptionWarning",
    "ignore::statspai.exceptions.ConvergenceWarning",
)


def _read(name):
    return pd.read_csv(FIX / name, float_precision="round_trip")


@lru_cache(None)
def _runs(name):
    """Run-by-quantity frames of posterior means and sds."""
    if name.endswith(".csv"):
        d = _read(name)
        d["name"] = d["name"].replace(STATA_NAMES)
        return tuple(
            d.pivot(index="seed", columns="name", values=c) for c in ("mean", "sd")
        )
    d = json.loads((FIX / name).read_text(encoding="utf-8"))
    return tuple(
        pd.DataFrame(np.array(d[c], dtype=float), columns=d["names"], index=d["seeds"])
        for c in ("mean", "sd")
    )


def _upper(a, b):
    """Upper 95 percent bound of ``|mean(a) - mean(b)|`` (Welch)."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


@pytest.mark.parametrize("case", list(RUNS))
def test_posterior_means_and_sds_are_equivalent(case):
    our_mean, our_sd = _runs(RUNS[case][0])
    ref_mean, ref_sd = _runs(RUNS[case][1])
    names = list(our_mean.columns)
    assert sorted(names) == sorted(ref_mean.columns)
    seeds = [1000 + 100000 * k for k in range(101, 101 + K)]
    assert list(our_mean.index) == list(ref_mean.index) == seeds
    upper = _upper(our_mean, ref_mean[names]) / ref_sd[names].mean()
    assert upper.max() < DELTA_MEAN, upper.round(4).to_dict()
    upper_sd = _upper(np.log(our_sd), np.log(ref_sd[names]))
    assert upper_sd.max() < DELTA_LOG_SD, upper_sd.round(4).to_dict()


# --------------------------------------------------------------------- #
#  One tree: the exact posterior
# --------------------------------------------------------------------- #


def _exact_tree(min_leaf, k=2.0, base=0.95, power=2.0):
    """Posterior mean of f on the 6 by 3 grid and of the number of leaves for
    one Chipman-George-McCulloch tree with a known error variance, summing
    over all trees by recursion on boxes of covariate values (no depth
    limit; a box of one cell cannot be split)."""
    d = _read("seed1_tree.csv")
    x1, x2, y = (d[c].to_numpy() for c in ("x1", "x2", "y"))
    scale, centre = np.ptp(y), (y.max() + y.min()) / 2
    z = (y - centre) / scale
    Z = np.column_stack([np.ones(len(z)), x1, x2])
    e = z - Z @ np.linalg.lstsq(Z, z, rcond=None)[0]
    s2, t2 = e @ e / (len(z) - 3), (0.5 / k) ** 2

    @lru_cache(None)
    def leaf(a, b, c, f):
        m = (x1 >= a) & (x1 <= b) & (x2 >= c) & (x2 <= f)
        if m.sum() < min_leaf:
            return 0.0, 0.0
        den, s = s2 + m.sum() * t2, z[m].sum()
        return np.sqrt(s2 / den) * np.exp(t2 * s * s / (2 * s2 * den)), t2 * s / den

    @lru_cache(None)
    def box(a, b, c, f, depth):
        """Total weight of the subtrees on a box, the same times f and times
        the number of leaves."""
        like, mu = leaf(a, b, c, f)
        fit = np.zeros((6, 3))
        fit[a : b + 1, c : f + 1] = mu
        free = (b > a) + (f > c)
        if not free:
            return like, like * fit, like
        split = base * (1 + depth) ** -power
        W = S = (1 - split) * like
        G = W * fit
        rules = [((a, q, c, f), (q + 1, b, c, f), b - a) for q in range(a, b)]
        rules += [((a, b, c, q), (a, b, q + 1, f), f - c) for q in range(c, f)]
        for left, right, cuts in rules:
            w = split / free / cuts
            Wl, Gl, Sl = box(*left, depth + 1)
            Wr, Gr, Sr = box(*right, depth + 1)
            W += w * Wl * Wr
            G = G + w * (Gl * Wr + Gr * Wl)
            S += w * (Sl * Wr + Sr * Wl)
        return W, G, S

    W, G, S = box(0, 5, 0, 2, 0)
    return np.r_[centre + scale * (G / W).ravel(), S / W]


@pytest.mark.parametrize("side", [0, 1], ids=["StatsPAI", "dbarts"])
def test_single_tree_runs_are_equivalent_to_the_exact_posterior(side):
    mean, sd = _runs(RUNS["tree"][side])
    se = mean.std(ddof=1) / np.sqrt(K)
    upper = (mean.mean() - _exact_tree(1)).abs() + stats.t.ppf(0.95, K - 1) * se
    assert (upper / sd.mean()).max() < DELTA_MEAN


def test_single_tree_posterior_is_missed_by_the_change_move_of_dbarts():
    """Why the change move is off in the study. With dbarts' default moves
    the 20 runs agree with each other and not with the exact posterior, which
    the same program reproduces without that move."""
    mean, _ = _runs(OTHER["tree_change"])
    z = (mean.mean() - _exact_tree(1)) / (mean.std(ddof=1) / np.sqrt(K))
    assert z.abs().max() > 10


@pytest.mark.parametrize("min_leaf", [1, 5])
def test_bart_single_tree_chain_against_the_exact_posterior(min_leaf):
    fit = sp.bart(
        "y ~ x1 + x2",
        _read("seed1_tree.csv"),
        n_trees=1,
        min_leaf=min_leaf,
        nu=1e9,
        draws=40000,
        burnin=1000,
        seed=3,
    )
    grid = pd.DataFrame(
        [(i, j) for i in range(6) for j in range(3)], columns=["x1", "x2"]
    )
    draws = np.column_stack([fit.predict_draws(grid), fit._state["leaves"]])
    means = draws.reshape(40, 1000, -1).mean(axis=1)
    z = (means.mean(axis=0) - _exact_tree(min_leaf)) / (
        means.std(axis=0, ddof=1) / np.sqrt(40)
    )
    assert np.abs(z).max() < 4.5, z.round(2)


# --------------------------------------------------------------------- #
#  The default stochastic volatility sampler
# --------------------------------------------------------------------- #


def test_default_stochvol_bias_is_bounded():
    """Not an equivalence claim at the margin of the study. The default stops
    at the seven-normal approximation, which moves the posterior mean of mu;
    the assertion bounds every quantity by a fifth of a posterior standard
    deviation, twice the margin of the study."""
    mean, sd = _runs(OTHER["stochvol_default"])
    ref_mean, ref_sd = _runs(RUNS["stochvol"][1])
    upper = _upper(mean, ref_mean) / ref_sd.mean()
    assert upper.max() < 2 * DELTA_MEAN, upper.round(4).to_dict()


# --------------------------------------------------------------------- #
#  One short live chain per function
# --------------------------------------------------------------------- #


def _live(case, draws, study_draws, skip=()):
    """Posterior means of a short chain against the reference runs, within
    4.5 Monte Carlo standard errors. The error of the chain is the spread of
    our study runs, scaled to its length."""
    names = [n for n in _runs(RUNS[case][0])[0].columns if n not in skip]
    ref_mean = _runs(RUNS[case][1])[0][names]
    spread = _runs(RUNS[case][0])[0][names].var(ddof=1) * study_draws / len(draws)
    se = np.sqrt(spread + ref_mean.var(ddof=1) / K)
    z = (draws[names].mean() - ref_mean.mean()) / se
    assert z.abs().max() < 4.5, z.round(2).to_dict()


def _generator():
    spec = importlib.util.spec_from_file_location(
        "_generate_seed1_py", FIX / "_generate_seed1_py.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bayes_clogit_live_chain():
    fit = sp.bayes_clogit(
        _read("bayes_choice_panel.csv"),
        "choice",
        ["price", "feat"],
        chid="case",
        alt="brand",
        prior_var=100.0,
        draws=2500,
        burnin=500,
        seed=3,
    )
    _live("clogit", fit.draws, 10000)
    _live("clogit_stata", fit.draws, 10000)


def test_bayes_mnprobit_live_chain():
    fit = sp.bayes_mnprobit(
        "choice ~ price + feat",
        _read("bayes_choice_panel.csv"),
        chid="case",
        alt="brand",
        prior_var=100.0,
        sigma_prior=(5, 5 * np.eye(2)),
        draws=4000,
        burnin=1000,
        seed=3,
    )
    _live("mnprobit", fit.draws, 40000)


def test_bayes_mvn_mixture_live_chain():
    fit = sp.bayes_mvn_mixture(
        _read("bayes_choice_mixture.csv"),
        components=2,
        alpha=2.0,
        prior_mean=[0.0, 0.0],
        mean_precision=0.25,
        scale_prior=(8, 4 * np.eye(2)),
        draws=2000,
        burnin=500,
        seed=3,
    )
    points = _generator().POINTS
    draws = fit.draws.copy()
    dens = np.exp(fit.log_lik(pd.DataFrame(points, columns=["x1", "x2"])))
    for i in range(len(points)):
        draws[f"density[{i + 1}]"] = dens[:, i]
    _live("mixture", draws, 6000)


def test_tvp_var_sv_live_chain():
    gen = _generator()
    d = _read("tvp_var_sv.csv").iloc[: gen.TVP_ROWS]
    assert (FIX / "seed1_tvp_va.json").exists()
    fit = sp.tvp_var_sv(
        d,
        variables=["x", "z"],
        lags=1,
        training=41,
        prior=gen.tvp_prior(d[["x", "z"]].to_numpy()),
        draws=1000,
        burnin=600,
        thin=3,
        seed=3,
    )
    t = [v - 1 for v in gen.TVP_DATES]
    out = {}
    for i in t:
        out[f"log_sd_x[{i + 1}]"] = fit.logsig_draws[:, i, 0]
        out[f"log_sd_z[{i + 1}]"] = fit.logsig_draws[:, i, 1]
        out[f"x_on_L1x[{i + 1}]"] = fit.coef_draws[:, i, 0, 0]
        out[f"a21[{i + 1}]"] = fit.a_draws[:, i, 0]
    # 3,000 sweeps against 30,000
    _live("tvp", pd.DataFrame(out), 10000)


def test_bart_live_chain():
    fit = sp.bart(
        "y ~ x1 + x2 + x3",
        _read("seed1_bart.csv"),
        n_trees=30,
        min_leaf=1,
        draws=4000,
        burnin=1000,
        seed=3,
    )
    f = fit.predict_draws(_read("seed1_bart_points.csv"))
    draws = pd.DataFrame(f, columns=[f"f[{i + 1}]" for i in range(f.shape[1])])
    draws["sigma"] = fit.sigma.to_numpy()
    _live("bart", draws, 20000)


def test_bart_causal_live_chain():
    fit = sp.bart_causal(
        _read("bart_causal_data.csv"),
        "y",
        "z",
        ["x1", "x2", "x3"],
        method="bart",
        min_leaf=1,
        cut_grid="range",
        propensity="pi",
        draws=3000,
        burnin=1000,
        chains=1,
        seed=3,
    )
    draws = pd.DataFrame({f"cate[{i + 1}]": fit.tau_draws[:, i] for i in range(5)})
    draws["ate"] = fit.draws.to_numpy()
    _live("causal_bart", draws, 20000)


def test_stochvol_live_chain():
    fit = sp.stochvol(
        _read("stochvol_returns.csv")["y"],
        mu_prior=(0.0, 100.0),
        phi_prior=(5.0, 1.5),
        sigma_prior=1.0,
        correct_mixture=True,
        draws=3000,
        burnin=1000,
        seed=3,
    )
    draws = fit.draws.copy()
    for t in (1, 500, 1000, 1500):
        draws[f"h[{t}]"] = fit._extras["log_vol"][:, t - 1].astype(float)
    _live("stochvol", draws, 30000)
