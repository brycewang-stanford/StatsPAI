"""Bayesian choice, mixture and hierarchical models against long chains of R
``bayesm`` 3.1.7, ``MCMCpack`` 1.7.2 and Stata 18 ``bayes:``.

All samplers are random, so agreement is judged in standard errors: the
difference of two posterior means over the combined Monte Carlo standard
error (effective sample sizes on both sides). ``BOUND`` is 4.5 because some
sixty means are compared. This shows agreement within Monte Carlo error, not
digit-by-digit equality; the exact checks (quadrature, enumeration, closed
forms) are in ``tests/test_bayes_choice.py``. Only the likelihood of the
non-homothetic logit is deterministic and is compared to 1e-8.

Fixtures: ``_fixtures/_generate_bayes_choice.R``,
``_generate_bayes_choice_Stata.do`` and ``_generate_bayes_choice_data.py``
(synthetic data).

Not compared, because the reference does not run or does not give the
posterior of its documented model: ``bayesm::rDPGibbs`` with random
base-measure parameters, and ``MCMCpack::MCMChpoisson`` (an error under R 4.2
and later; Stata ``mepoisson`` takes its place).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

import statspai as sp
from statspai.mcmc._mvn_core import NormalMixture
from statspai.mcmc.nonhomothetic import NonhomotheticModel

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "bayes_choice_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "bayes_choice_Stata.csv").set_index(["model", "name"])
BOUND = 4.5

pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.AssumptionWarning",
    "ignore::statspai.exceptions.ConvergenceWarning",
)


def read(name):
    return pd.read_csv(FIX / f"bayes_choice_{name}.csv")


def against_r(section, draws, sd_tol=0.15, skip=()):
    """Means within the Monte Carlo error; log ratio of the standard
    deviations below ``sd_tol`` plus four of its own standard errors, about
    1 / sqrt(2 ess) for a normal posterior (``sd_tol`` covers the skewed
    variances)."""
    ref = pd.DataFrame(R[section]).set_index("name")
    names = [n for n in ref.index if n in draws and n not in skip]
    assert set(ref.index) - set(names) <= set(skip)
    ref = ref.loc[names]
    s = sp.mcmc_summary(draws[names])
    se = np.sqrt(s["sd"] ** 2 / s["ess"] + ref["sd"] ** 2 / ref["ess"])
    z = (s["mean"] - ref["mean"]) / se
    assert z.abs().max() < BOUND, z.round(1).to_dict()
    ratio = s["sd"] / ref["sd"]
    slack = sd_tol + 4 / np.sqrt(2 * np.minimum(s["ess"], ref["ess"]))
    assert (np.abs(np.log(ratio)) < slack).all(), ratio.round(2).to_dict()


def against_stata(model, fit, names):
    t = fit.table.loc[list(names)]
    ref = STATA.loc[model].loc[list(names.values())]
    se = np.hypot(t["sd"] / np.sqrt(t["ess"]), ref["mcse"].to_numpy())
    z = (t["mean"] - ref["mean"].to_numpy()) / se
    assert z.abs().max() < BOUND, z.round(1).to_dict()
    ratio = t["sd"] / ref["sd"].to_numpy()
    np.testing.assert_allclose(ratio, 1.0, atol=0.12)


# ---------------------------------------------------------------- choice models


def test_conditional_logit_against_bayesm_and_stata():
    fit = sp.bayes_clogit(
        read("panel"),
        "choice",
        ["price", "feat"],
        chid="case",
        alt="brand",
        draws=8000,
        seed=1,
    )
    against_r("mnl", fit.draws)
    names = {"price": "price", "feat": "feat", "2:Intercept": "b2"}
    against_stata("clogit", fit, {**names, "3:Intercept": "b3"})


def test_multinomial_probit_with_attributes_against_rmnpgibbs():
    fit = sp.bayes_mnprobit(
        "choice ~ price + feat",
        read("panel"),
        chid="case",
        alt="brand",
        prior_var=100.0,
        sigma_prior=(5, 5 * np.eye(2)),
        draws=3500,
        seed=2,
    )
    against_r("mnp", fit.draws, sd_tol=0.25)


@pytest.mark.parametrize(
    "section, kw",
    [
        ("hmnl", {}),
        # mean precision 1: with bayesm's default 0.01 neither sampler mixes
        (
            "hmnl2",
            {
                "components": 2,
                "mean_precision": 1.0,
                "scale_prior": (10, 10 * np.eye(2)),
            },
        ),
        (
            "hmnldp",
            {
                "components": "dp",
                "mean_precision": 0.1,
                "scale_prior": (5, 5 * np.eye(2)),
            },
        ),
    ],
)
def test_hierarchical_logit_against_bayesm(section, kw):
    kw = dict(kw)
    if section == "hmnldp":
        # bayesm was run with the concentration held at one point of its grid
        kw["alpha"] = float(np.mean(R["hmnldp_alpha"]))
    fit = sp.bayes_mixlogit(
        read("panel"),
        "choice",
        "case",
        x_random=["price", "feat"],
        alt="brand",
        panel_id="person",
        unit_regressors=["z"],
        draws=3000,
        burnin=1200,
        seed=1,
        **kw,
    )
    draws = fit.draws.copy()
    units = fit.unit_coefficients(what="draws")
    for i in (0, 39):
        for j, x in enumerate(("price", "feat")):
            draws[f"unit{i}:{x}"] = units[:, i, j]
    skip = ()
    if section == "hmnldp":
        # a unit alone in its cluster has a heavy left tail here (bayesm's
        # chain has 584 effective draws of it): compare the median
        skip = ("unit0:price",)
        ref = pd.DataFrame(R[section]).set_index("name").loc["unit0:price"]
        assert abs(draws["unit0:price"].median() - ref["q50"]) < 0.1 * ref["sd"]
    against_r(section, draws, sd_tol=0.2, skip=skip)


def test_nonhomothetic_likelihood_equals_llnhlogit():
    ref = R["nhlogit"]
    lp = np.array(ref["lnprice"], dtype=float)
    E = np.array(ref["expend"], dtype=float)
    chosen = np.array(ref["choice"], dtype=int) - 1
    theta = np.array(ref["theta"], dtype=float)
    J = lp.shape[1]
    model = NonhomotheticModel(
        lp, np.ones(lp.shape, bool), chosen, E, 0, [], np.zeros(8), np.ones(8)
    )
    for t, want in zip(theta, ref["loglik"]):
        # bayesm's order: alpha (all J), kappa (J), gamma, tau. A constant
        # moved from every alpha to every kappa changes nothing, which puts
        # alpha_1 at zero.
        u = np.r_[t[1:J] - t[0], t[J : 2 * J] + t[0], t[2 * J : -1], np.log(t[-1])]
        assert model.log_lik(u) == pytest.approx(want, rel=1e-8)


def test_scale_usage_against_rscaleusage():
    """``rscaleUsage`` draws ``Lambda`` on a grid that contains singular
    matrices and never leaves one, so the reference pools the 33 of 40 short
    chains that did not reach one. ``e`` moves slowly there: chains started at
    0 and at 0.1 still differ, and the posterior mean must lie between them."""
    fit = sp.bayes_scale_usage(read("ratings"), draws=5000, burnin=1500, seed=1)
    ref = pd.DataFrame(R["scale"]).set_index("name")
    people = [f"{what}{i}" for what in ("tau", "sigma") for i in (1, 2, 3)]
    against_r("scale", fit.draws, skip=("e", *people))
    ends = R["scale_chains"]
    assert ends["e_from_0"] < fit.params["e"] < ends["e_from_0.1"]
    # a respondent's location and spread, against the sd of his own posterior
    for i in range(3):
        for what in ("tau", "sigma"):
            r = ref.loc[f"{what}{i + 1}"]
            assert abs(fit.respondents[what].iloc[i] - r["mean"]) < 0.15 * r["sd"]


# --------------------------------------------------- mixtures of normals, IV


POINTS = pd.DataFrame([[-1, 0.5], [1.5, 2], [0, 1], [3, 0]])


@pytest.mark.parametrize("section", ["nmix", "dpfix"])
def test_mixture_density_against_bayesm(section):
    x = read("mixture")
    if section == "nmix":
        kw = dict(
            components=3, alpha=2.0, prior_mean=[0, 0], scale_prior=(5, 2 * np.eye(2))
        )
    else:
        kw = dict(
            components="dp",
            alpha=float(np.mean(R["dpfix_alpha"])),
            mean_precision=0.1,
            scale_prior=(5, np.diag(5 * x.var().to_numpy())),
        )
    fit = sp.bayes_mvn_mixture(x, draws=4000, seed=1, **kw)
    pts = POINTS.set_axis(x.columns, axis=1)
    draws = fit.draws.copy()
    f = np.exp(fit.log_lik(pts))
    for i in range(4):
        draws[f"f{i + 1}"] = f[:, i]
    ref = pd.DataFrame(R[section]).set_index("name")
    if section == "dpfix":
        # bayesm keeps one predictive component per draw: same mean, another
        # spread
        names = [c for c in ref.index if c in draws]
        s = sp.mcmc_summary(draws[names])
        r = ref.loc[names]
        z = (s["mean"] - r["mean"]) / np.sqrt(
            s["sd"] ** 2 / s["ess"] + r["sd"] ** 2 / r["ess"]
        )
        assert z.abs().max() < BOUND
    else:
        against_r(section, draws, skip=tuple(set(ref.index) - set(draws)))


def test_iv_with_dp_errors_against_rivdp(monkeypatch):
    """``rivDP`` accepts only its default prior of the concentration, a power
    prior on a grid of 20 points; the same one is used here."""
    seen = np.array(R["ivdp_alpha"])
    grid = seen[0] + (seen[1] - seen[0]) * np.arange(20)
    power = 0.8 * np.log(np.maximum(1 - (grid - grid[0]) / np.ptp(grid), 1e-300))

    def update(self, rng, mu, Sigma):
        n = self.cnt.sum()
        lp = power + self.occupied * np.log(grid) + gammaln(grid) - gammaln(n + grid)
        c = np.cumsum(np.exp(lp - lp.max()))
        self.alpha = float(grid[np.searchsorted(c, rng.random() * c[-1])])

    monkeypatch.setattr(NormalMixture, "update_hyper", update)
    d = read("iv")
    # rivDP divides y and d by their standard deviations
    scale = 2.5 * np.diag([d["d"].var(), d["y"].var()])
    fit = sp.bayes_ivreg(
        "y ~ w + (d ~ z1 + z2)",
        d,
        prior_var=200.0,
        first_stage_prior_var=100.0,
        errors="dp",
        sigma_prior=(5, scale),
        draws=5000,
        burnin=1000,
        seed=1,
    )
    against_r("ivdp", fit.draws, skip=("alpha",))


# ---------------------------------------------------------- hierarchical models


def test_group_variances_and_unit_regressors_against_rhierlinearmodel():
    g = read("groups")
    fit = sp.bayes_mixed(
        "y ~ x",
        g,
        group="g",
        random=["x"],
        unit_regressors=["z"],
        error_variance="group",
        re_prior=(5, 1.0),
        delta_prior=(0, 0.01),
        draws=3500,
        burnin=500,
        seed=1,
    )
    draws = fit.draws.copy()
    draws["s2_0"] = fit.group_sigma2_draws[:, 0]
    draws["s2_1"] = fit.group_sigma2_draws[:, 1]
    b, z0 = fit.random_draws[:, 0, :], g["z"].iloc[0]
    draws["b0:Intercept"] = b[:, 0] + draws["Intercept"] + z0 * draws["z"]
    draws["b0:x"] = b[:, 1] + draws["x"] + z0 * draws["x:z"]
    against_r("hlm", draws)


def test_observation_error_logit_against_mcmchlogit():
    fit = sp.bayes_mixed(
        "yes ~ x",
        read("groups"),
        group="g",
        random=["x"],
        family="logit",
        obs_error=True,
        prior_var=100.0,
        re_prior=(4, 0.25),
        sigma2_prior=(20, 18.0),
        draws=3000,
        burnin=500,
        seed=1,
    )
    against_r("logit", fit.draws, sd_tol=0.2)


@pytest.mark.parametrize("sampler", ["polya-gamma", "metropolis"])
def test_random_intercept_logit_against_stata(sampler):
    fit = sp.bayes_mixed(
        "yes ~ x",
        read("groups"),
        group="g",
        family="logit",
        sampler=sampler,
        prior_var=100.0,
        re_prior=(3, 1 / 3),
        draws=3500,
        burnin=1000,
        seed=2,
    )
    names = {"x": "x", "Intercept": "_cons"}
    against_stata("melogit", fit, names)
    v, r = fit.table.loc["var(Intercept)"], STATA.loc[("melogit", "sigma2")]
    se = np.hypot(v["sd"] / np.sqrt(v["ess"]), r["mcse"])
    assert abs(v["mean"] - r["mean"]) < BOUND * se


def test_poisson_with_observation_error_against_stata():
    fit = sp.bayes_mixed(
        "count ~ x",
        read("groups"),
        group="g",
        family="poisson",
        obs_error=True,
        prior_var=100.0,
        re_prior=(3, 1 / 3),
        sigma2_prior=(6, 1.0),
        draws=5000,
        burnin=500,
        seed=1,
    )
    against_stata(
        "mepoisson",
        fit,
        {
            "x": "count:x",
            "Intercept": "count:_cons",
            "var(Intercept)": "U0:sigma2",
            "sigma2": "UU0:sigma2",
        },
    )
