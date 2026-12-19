"""Seed-replicated equivalence of seven Bayesian estimators with a reference
that samples the same posterior (parity round 2026-12-20, package blocked).
Evidence grade T3: equivalence, not parity, no digit is pinned.

* ``sp.bayes_ucm``: R ``bsts`` (local level)
* ``sp.bayes_cox(baseline='piecewise')``: Stata ``bayes: streg,
  distribution(exponential)`` on ``stsplit`` data
* ``sp.bayes_shrink``: ``monomvn::blasso`` (lasso), ``bayesreg`` (horseshoe)
* ``sp.bayes_mixture``: ``bayesm::rnmixGibbs``
* ``sp.bayes_method_comparison``: the documented model written in JAGS
* ``sp.bayes_principal_strat``: ``PStrata`` (binary outcome), the documented
  model written in Stan with the strata summed out (normal outcome)
* ``sp.bayes_synth``: ``bsynth`` on series it would not rescale

Every pair has the same likelihood and the same priors; the generators state
the reparameterisations. For the two models written for this study the
reference is the general-purpose sampler: they check that our sampler draws
from the posterior our documentation states, not that a published package
fits the same model.

Protocol (``_fixtures/_generate_bayes3_seedmc_py.py``, written before either
side was run): 20 runs per side, seeds 1000 + 100000 k; posterior means within
0.1 posterior standard deviations and log ratios of posterior standard
deviations within 0.1, every parameter, by two one-sided tests at 5 percent
with Welch degrees of freedom. Where quadrature is feasible both sides are
also held to the exact posterior with the same margins.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DELTA_MEAN = 0.1  # posterior standard deviations
DELTA_LOG_SD = 0.1
K = 20
# case: (StatsPAI runs, reference runs)
RUNS = {
    "ucm": ("bayes3_ucm_py.json", "bayes3_ucm_R.json"),
    "cox": ("bayes3_cox_py.json", "bayes3_cox_Stata.csv"),
    "lasso": ("bayes3_lasso_py.json", "bayes3_lasso_R.json"),
    "horseshoe": ("bayes3_horseshoe_py.json", "bayes3_horseshoe_R.json"),
    "mixture": ("bayes3_mixture_py.json", "bayes3_mixture_R.json"),
    "methods": ("bayes3_methods_py.json", "bayes3_methods_R.json"),
    "strata_binary": ("bayes3_strata_binary_py.json", "bayes3_strata_binary_R.json"),
    "strata_normal": ("bayes3_strata_normal_py.json", "bayes3_strata_normal_R.json"),
    "synth": ("bayes3_synth_py.json", "bayes3_synth_R.json"),
}
CASES = list(RUNS)

pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.AssumptionWarning",
    "ignore::statspai.exceptions.ConvergenceWarning",
)


def _read(name):
    return pd.read_csv(FIX / name, float_precision="round_trip")


def _side(case, which):
    """Run-by-parameter frames of posterior means and sds."""
    if case == "cox" and which == "ref":
        d = _read(RUNS[case][1])
        names = list(dict.fromkeys(d["name"]))
        return tuple(
            d.pivot(index="seed", columns="name", values=c)[names]
            for c in ("mean", "sd")
        )
    name = RUNS[case][0 if which == "py" else 1]
    d = json.loads((FIX / name).read_text(encoding="utf-8"))
    return tuple(
        pd.DataFrame(np.array(d[c], dtype=float), columns=d["names"])
        for c in ("mean", "sd")
    )


def _upper(a, b):
    """Upper 95 percent bound of ``|mean(a) - mean(b)|`` (Welch)."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


@pytest.mark.parametrize("case", CASES)
def test_posterior_means_and_sds_are_equivalent(case):
    ref_mean, ref_sd = _side(case, "ref")
    our_mean, our_sd = _side(case, "py")
    names = list(ref_mean.columns)
    assert len(ref_mean) == len(our_mean) == K
    upper = _upper(our_mean[names], ref_mean) / ref_sd.mean()
    assert upper.max() < DELTA_MEAN, upper.round(4).to_dict()
    # no sd is reported for the smoothed level and the baseline levels
    both = [n for n in names if our_sd[n].notna().all()]
    assert len(both) >= 2
    upper_sd = _upper(np.log(our_sd[both]), np.log(ref_sd[both]))
    assert upper_sd.max() < DELTA_LOG_SD, upper_sd.round(4).to_dict()


# --------------------------------------------------------------------- #
#  Exact posteriors by quadrature
# --------------------------------------------------------------------- #


def _moments(logp, values):
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mean = {k: float((w * v).sum()) for k, v in values.items()}
    sd = {k: float(np.sqrt((w * (v - mean[k]) ** 2).sum())) for k, v in values.items()}
    return w, mean, sd


def _exact_ucm():
    """The two variances on a grid of their logs, the level filtered out."""
    y = _read("bayes3_local_level.csv")["y"].to_numpy()
    le, lt = np.meshgrid(
        np.linspace(-2.0, 1.5, 141), np.linspace(-5.0, 1.5, 181), indexing="ij"
    )
    ve, vt = np.exp(le), np.exp(lt)
    logp = -2 * le - 2 / ve - 2 * lt - 0.5 / vt  # IG(2, 2), IG(2, 0.5), Jacobian
    m, p = np.full_like(ve, 3.0), np.full_like(ve, 1e4)
    for obs in y:
        p = p + vt
        f = p + ve
        logp += -0.5 * (np.log(f) + (obs - m) ** 2 / f)
        m, p = m + p / f * (obs - m), p * ve / f
    vals = {"sigma_irregular": np.sqrt(ve), "sigma_trend": np.sqrt(vt)}
    w, mean, sd = _moments(logp, vals)
    mean["level[120]"] = float((w * m).sum())
    sd["level[120]"] = float(
        np.sqrt((w * (p + (m - mean["level[120]"]) ** 2)).sum())
    )  # fmt: skip
    return mean, sd


def _exact_cox():
    """Two coefficients on a grid, the Gamma(2, 2) levels integrated out."""
    d = _read("bayes3_survival.csv")
    t, died = d["time"].to_numpy(), d["died"].to_numpy()
    lo, hi = np.array([0.0, 0.4, 1.0]), np.array([0.4, 1.0, np.inf])
    expo = np.clip(np.minimum(t[:, None], hi) - lo, 0.0, None)
    events = np.array([died[(t > a) & (t <= b)].sum() for a, b in zip(lo, hi)])
    bx, bz = np.meshgrid(
        np.linspace(-0.5, 1.7, 111), np.linspace(-2.0, 1.4, 121), indexing="ij"
    )
    eta = bx[..., None] * d["x"].to_numpy() + bz[..., None] * d["z"].to_numpy()
    tot = np.exp(eta) @ expo
    logp = (eta * died).sum(-1) - ((2 + events) * np.log(2 + tot)).sum(-1)
    logp -= 0.5 * (bx**2 + bz**2) / 100
    vals = {"x": bx, "z": bz}
    w, mean, sd = _moments(logp, vals)
    for j in range(3):
        a, b = 2 + events[j], 2 + tot[..., j]
        m1, m2 = (w * a / b).sum(), (w * a * (a + 1) / b**2).sum()
        mean[f"h{j + 1}"], sd[f"h{j + 1}"] = m1, np.sqrt(m2 - m1**2)
    return mean, sd


def _exact_synth():
    """Two free weights and sigma on a grid; the mean post-period noise of
    the effect is normal given sigma."""
    wide = _read("bayes3_panel.csv").pivot(index="time", columns="unit", values="y")
    y, D = wide["TR"].to_numpy(), wide[["d1", "d2", "d3"]].to_numpy()
    # simplex as w1 = u, w2 = (1 - u) v with Jacobian 1 - u, at midpoints
    g = (np.arange(120) + 0.5) / 120
    u, v = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
    W = np.column_stack([u, (1 - u) * v, (1 - u) * (1 - v)])
    ssr = ((y[:20, None] - D[:20] @ W.T) ** 2).sum(axis=0)
    s = np.linspace(0.2, 2.0, 200)
    logp = -20 * np.log(s) - 0.5 * ssr[:, None] / s**2 - 0.5 * s**2
    logp += np.log1p(-u)[:, None]
    att = np.broadcast_to(
        (y[20:].mean() - W @ D[20:].mean(axis=0))[:, None], logp.shape
    )
    vals = {"att": att, "sigma": np.broadcast_to(s, logp.shape)}
    vals.update({f"w{j + 1}": np.broadcast_to(W[:, [j]], logp.shape) for j in range(3)})
    w, mean, sd = _moments(logp, vals)
    sd["att"] = float(np.sqrt(sd["att"] ** 2 + (w * s**2).sum() / 8))
    return mean, sd


@pytest.mark.parametrize("side", ["py", "ref"])
@pytest.mark.parametrize(
    "case, exact", [("ucm", _exact_ucm), ("cox", _exact_cox), ("synth", _exact_synth)]
)
def test_both_sides_are_equivalent_to_the_exact_posterior(case, exact, side):
    mean, sd = exact()
    names = list(mean)
    got_mean, got_sd = _side(case, side)

    def upper(got, true):
        se = got.std(ddof=1) / np.sqrt(len(got))
        return (got.mean() - true).abs() + stats.t.ppf(0.95, len(got) - 1) * se

    up = upper(got_mean[names], pd.Series(mean)) / pd.Series(sd)
    assert up.max() < DELTA_MEAN, up.round(4).to_dict()
    both = [n for n in names if got_sd[n].notna().all()]
    up = upper(np.log(got_sd[both]), np.log(pd.Series(sd)[both]))
    assert up.max() < DELTA_LOG_SD, up.round(4).to_dict()


# --------------------------------------------------------------------- #
#  One short live chain per function
# --------------------------------------------------------------------- #


def _live(case, fit, skip=()):
    ref_mean, ref_sd = _side(case, "ref")
    names = [n for n in ref_mean.columns if n in fit.table.index and n not in skip]
    assert len(names) >= 2
    t = fit.table.loc[names]
    bound = 4 * t["mcse"] + DELTA_MEAN * ref_sd.mean()[names]
    gap = (t["mean"] - ref_mean.mean()[names]).abs()
    assert (gap < bound).all(), (gap / bound).round(3).to_dict()


def test_bayes_ucm_live_chain_against_bsts():
    fit = sp.bayes_ucm(
        _read("bayes3_local_level.csv")["y"].to_numpy(),
        variance_prior={"irregular": ("invgamma", 2, 2), "trend": ("invgamma", 2, 0.5)},
        initial_prior=(3.0, 1e4),
        draws=3000,
        burnin=500,
        seed=3,
    )
    _live("ucm", fit)


def test_bayes_cox_live_chain_against_streg():
    fit = sp.bayes_cox(
        "Surv(time, died) ~ x + z",
        _read("bayes3_survival.csv"),
        baseline="piecewise",
        cuts=[0.4, 1.0],
        baseline_prior=(2.0, 2.0),
        prior_var=100.0,
        draws=4000,
        burnin=500,
        seed=3,
    )
    _live("cox", fit)


@pytest.mark.parametrize("case", ["lasso", "horseshoe"])
def test_bayes_shrink_live_chain(case):
    d = _read("bayes3_regression.csv")
    own = (
        {"prior": "lasso", "lam_prior": (2.0, 0.1), "sigma2_prior": (4.0, 4.0)}
        if case == "lasso"
        else {
            "prior": "horseshoe",
            "global_scale": 1 / np.sqrt(len(d) - 1),
            "sigma2_prior": (1e-8, 1e-8),
        }
    )
    fit = sp.bayes_shrink(
        "y ~ a + b + c + d", d, **own, draws=4000, burnin=1000, seed=3
    )
    _live(case, fit)


def test_bayes_mixture_live_chain_against_rnmixgibbs():
    fit = sp.bayes_mixture(
        "y ~ 1",
        _read("bayes3_mixture.csv"),
        components=2,
        alpha=2.0,
        prior_mean=0.0,
        prior_scale=20.0,
        sigma2_prior=(4.0, 4.0),
        draws=2000,
        burnin=500,
        seed=3,
    )
    _live("mixture", fit)


def test_bayes_method_comparison_live_chain_against_jags():
    fit = sp.bayes_method_comparison(
        _read("bayes3_methods.csv"),
        "old",
        "new",
        id="id",
        prior_var=(100.0, 4.0),
        true_prior=(0.0, 100.0),
        variance_prior=(2.0, 1.0),
        sigma_prior=(4.0, 1.0),
        draws=4000,
        burnin=500,
        seed=3,
    )
    _live("methods", fit)


@pytest.mark.parametrize("case, y", [("strata_binary", "b"), ("strata_normal", "y")])
def test_bayes_principal_strat_live_chain(case, y):
    fit = sp.bayes_principal_strat(
        _read("bayes3_strata.csv"),
        y,
        "w",
        "z",
        covariates=["x"],
        outcome="binary" if y == "b" else "normal",
        draws=1500,
        burnin=500,
        seed=3,
    )
    _live(case, fit)


def test_bayes_synth_live_chain_against_bsynth():
    pytest.importorskip("pymc")
    pytest.importorskip("arviz")
    fit = sp.bayes_synth(
        _read("bayes3_panel.csv"),
        outcome="y",
        unit="unit",
        time="time",
        treated_unit="TR",
        treatment_time=20,
        prior_noise=1.0,
        draws=1000,
        tune=500,
        chains=2,
        random_state=3,
    )
    ref_mean, ref_sd = _side("synth", "ref")
    sd = ref_sd["att"].mean()
    bound = 4 * fit.posterior_sd / np.sqrt(fit.ess) + DELTA_MEAN * sd
    assert abs(fit.posterior_mean - ref_mean["att"].mean()) < bound
