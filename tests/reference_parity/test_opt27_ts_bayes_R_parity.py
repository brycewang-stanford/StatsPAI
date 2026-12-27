"""Options of the Bayesian time-series models that no comparison had used: the
parts of the posteriors without simulation error, against R
(``_fixtures/_generate_opt27_ts_bayes.R``): the likelihood of KFAS for every
trend and cycle, rugarch's likelihood of an ARCH model given the first values,
and ``lm`` for an error-correction model given its cointegrating vectors.

The chain is only a vehicle here: a few draws, and the model behind them is
evaluated at stated parameters.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _bayes_vecm_core as vc
from statspai.timeseries import bayes_cointegration as bc

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_ts_bayes.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "opt27_ts_data.csv")
V = pd.read_csv(FIX / "var_dynamic_data.csv")[["p", "q", "r"]]
V = V.join(D[["x1", "x2"]].iloc[: len(V)])
SHORT = dict(draws=20, burnin=20, seed=1)


def close(a, b, rtol=1e-10, atol=0.0):
    a, b = (np.asarray(v, dtype=float).ravel() for v in (a, b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def fit_(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **{**SHORT, **kw})


# -- unobserved components ---------------------------------------------------------
def _ucm(row, **kw):
    cycle = None if row["cycle"] == "none" else row["cycle"]
    if cycle and "phi_prior" not in kw:
        # starting values inside the stationary region, whatever the prior
        kw["phi_prior"] = (0.0, 1.0)
    fit = fit_(
        sp.bayes_ucm,
        D["q"].iloc[:80],
        trend=row["trend"],
        cycle=cycle,
        irregular=row["irregular"],
        cycle_initial=row["start"],
        initial_prior=tuple(R["ucm"]["initial"]),
        **kw,
    )
    phi = {"ar1": [0.6], "ar2": [1.1, -0.5]}.get(cycle, [])
    value = {f"sigma_{k}": v for k, v in R["ucm"]["par"].items()}
    value.update({f"phi[{j + 1}]": v for j, v in enumerate(phi)})
    value["drift"] = R["ucm"]["par"]["drift"]
    return fit._model, np.array([value[k] for k in fit._model.names])


@pytest.mark.parametrize(
    "row",
    R["ucm"]["rows"],
    ids=lambda r: "-".join(str(v) for v in list(r.values())[:4]),
)
def test_unobserved_components_likelihood_is_that_of_kfas(row):
    model, theta = _ucm(row)
    close(model.log_likelihood(theta), row["ll"], 1e-9)


def test_unobserved_components_priors():
    row = {"trend": "rwdrift", "cycle": "ar2", "irregular": True, "start": "zero"}
    ref = R["ucm"]["prior"]
    one, th = _ucm(row, phi_prior=([1, -0.3], [0.2, 0.1]), drift_prior=(0.5, 4.0))
    two, _ = _ucm(row, phi_prior=(0.0, 1.0), drift_prior=(0.0, 25.0))
    gap = ref["phi"] + ref["drift"] - ref["phi0"] - ref["drift0"]
    close(one.log_prior(th) - two.log_prior(th), gap)


# -- conditional heteroskedasticity ---------------------------------------------------
X = D[["r1", "x1"]].assign(r1=100 * D["r1"])
MEAN, ARCH = [0.05, -0.08], [0.3, 0.24, 0.12]


@pytest.mark.parametrize("dist, nu", [("normal", []), ("t", [7]), ("t_scale", [5])])
def test_arch_likelihood_given_the_first_values_is_that_of_rugarch(dist, nu):
    """``t_scale``: rugarch's t has unit variance; with 5 degrees of freedom an
    unscaled one has 5/3, so its parameters are 5/3 times ours."""
    kw = dict(p=0, q=2, covariates=["x1"], dist=dist, presample="conditional")
    model = fit_(sp.bayes_garch, "r1", X, **kw)._model
    close(model.log_likelihood(np.array(MEAN + ARCH + nu)), R["arch"][dist], 1e-9)
    # lag weights 2/3 and 1/3 of one parameter, 0.36
    tied = fit_(sp.bayes_garch, "r1", X, arch_weights=R["arch"]["weights"], **kw)
    close(
        tied._model.log_likelihood(np.array(MEAN + [0.3, 0.36] + nu)),
        R["arch"][dist],
        1e-9,
    )


def test_garch_prior_densities():
    ref = R["garch_prior"]
    kw = dict(p=0, q=2, covariates=["x1"], dist="t")
    th = np.array(MEAN + ARCH + [7])
    base = fit_(sp.bayes_garch, "r1", X, **kw)._model
    flat = base.log_prior(th)
    # the simplex alpha1 + alpha2 < 1 has the area 1/2
    close(flat, ref["mean0"] + ref["nu0"] + np.log(2))
    own = fit_(sp.bayes_garch, "r1", X, mean_prior=(0.1, 0.25), nu_prior=0.3, **kw)
    close(own._model.log_prior(th), ref["mean"] + ref["nu"] + np.log(2))
    # without the restriction no area; explosive values are allowed
    free = fit_(sp.bayes_garch, "r1", X, stationary=False, **kw)._model
    close(free.log_prior(th), ref["mean0"] + ref["nu0"])
    wild = np.array(MEAN + [0.3, 0.9, 0.4, 7])
    assert base.log_prior(wild) == -np.inf < free.log_prior(wild)
    # with t_scale the prior is on nu itself, and nothing restricts the sum
    kw["dist"] = "t_scale"
    raw = fit_(sp.bayes_garch, "r1", X, nu_prior=0.3, **kw)._model
    close(raw.log_prior(np.r_[th[:-1], 5]), ref["mean0"] + ref["nu_scale"])
    # bounds cut the density and leave the rest as it is
    box = {"alpha[1]": (0.2, 0.5), "nu": (3.0, 9.0)}
    kw["dist"] = "t"
    cut = fit_(sp.bayes_garch, "r1", X, bounds=box, **kw)
    close(cut._model.log_prior(th), flat)
    assert cut._model.log_prior(np.r_[th[:-1], 9.5]) == -np.inf
    assert cut.draws["alpha[1]"].between(0.2, 0.5).all()


def test_garch_likelihood_of_two_lagged_variances_is_that_of_sp_garch():
    """``sp.garch`` is compared with Stata in
    test_garch_extensions_stata_parity.py."""
    data = pd.read_csv(FIX / "mgarch_data.csv")
    model = fit_(sp.bayes_garch, "r1", data, p=2, q=1)._model
    ml = sp.garch("r1", data=data, p=2, q=1)
    assert (ml.params > 0.01).all()
    order = ["mu", "omega", "alpha[1]", "beta[1]", "beta[2]"]
    close(model.log_likelihood(ml.params[order].to_numpy()), ml.log_likelihood, 1e-9)


# -- cointegration ---------------------------------------------------------------------
class _NoNoise:
    """Normal draws of zero: a draw is then the conditional mean."""

    def __init__(self):
        self._rng = np.random.default_rng(0)

    def standard_normal(self, size=None):
        return np.zeros(size)

    def __getattr__(self, name):
        return getattr(self._rng, name)


NAMES = ["p", "q", "r"]
CASES = {
    **{t: dict(trend=t, lags=1) for t in ("n", "rc", "c", "rt", "ct")},
    "lag3": dict(lags=3),
    "lag0": dict(lags=0),
    "rank2": dict(trend="rc", lags=2, rank=2),
    "exog": dict(lags=1, exog=["x1", "x2"]),
    "season": dict(lags=1, season=4),
    "both": dict(trend="rt", lags=2, rank=2, exog=["x1", "x2"], season=4),
}


@pytest.mark.parametrize("key", sorted(CASES))
def test_linear_cointegration_posterior_from_regressions(key, monkeypatch):
    """Given beta the model is a regression: composed in R from ``lm``."""
    kw, ref, seen = CASES[key], R["vecm"][key], {}

    def keep(*args, **kwargs):
        seen["model"] = vc.LinearBeta(*args, **kwargs)
        return seen["model"]

    monkeypatch.setattr(bc, "LinearBeta", keep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_vecm(V, NAMES, prior="linear", **SHORT, **kw)
    model = seen["model"]
    assert fit.model_info["n_effective"] == ref["T"]
    two, more = kw.get("rank", 1) == 2, kw.get("trend", "c") in ("rc", "rt")
    # the free elements, relation by relation
    if two:
        a, b = [[-0.6], [0.4]], [[-0.2], [0.1]]
        add = ([0.2], [-0.1]), ([0.1], [0.3])
    else:
        a, b, add = [[-0.8, 0.3]], [[-0.5, 0.1]], (([0.2],), ([-0.1],))
    if more:
        a, b = ([u + v for u, v in zip(m, w)] for m, w in zip((a, b), add))
    a, b = np.concatenate(a), np.concatenate(b)
    close(model.log_posterior(a) - model.log_posterior(b), ref["gap"], 1e-9)
    _, alpha, Gamma, _ = model.rest(_NoNoise(), a)
    close(np.vstack([alpha.T, Gamma]), ref["coef"], 1e-8, 1e-10)


def test_cointegration_pattern_prior_and_bounds(monkeypatch):
    models = []
    monkeypatch.setattr(
        bc, "LinearBeta", lambda *a: models.append(vc.LinearBeta(*a)) or models[-1]
    )
    kw = dict(prior="linear", lags=1, **SHORT)
    names = ["beta[q,_ce1]", "beta[r,_ce1]"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.bayes_vecm(V, NAMES, **kw)
        sp.bayes_vecm(
            V, NAMES, beta_prior=dict(zip(names, [(-1, 0.04), (0, 0.09)])), **kw
        )
        cut = sp.bayes_vecm(V, NAMES, beta_bounds={names[0]: (-0.9, -0.4)}, **kw)
        # the same relation solved for q: beta is ours times a constant
        sp.bayes_vecm(V, NAMES, beta_pattern=[np.nan, 1.0, np.nan], **kw)
    flat, normal, box, turned = models
    a, b = np.array([-0.8, 0.3]), np.array([-0.5, 0.1])

    def gap(m):
        return m.log_posterior(a) - m.log_posterior(b)

    close(gap(normal) - gap(flat), R["vecm_prior"]["normal"], 1e-9)
    close(gap(box), gap(flat), 1e-12)
    assert box.log_posterior(np.array([-0.95, 0.3])) == -np.inf
    assert cut.draws[names[0]].between(-0.9, -0.4).all()
    # the kernel is homogeneous of degree -K in beta (K = 3 series)
    at = [np.array([1 / -0.8, 0.3 / -0.8]), np.array([1 / -0.5, 0.1 / -0.5])]
    other = turned.log_posterior(at[0]) - turned.log_posterior(at[1])
    close(other - 3 * np.log(0.8 / 0.5), gap(flat), 1e-9)


def test_space_prior_centred_on_given_columns(monkeypatch):
    """The conditional means of the short run and of the long-run matrix, from
    the full Kronecker systems of the model in R."""
    ref, seen = R["space"], {}
    real = vc.kls_sweep

    def keep(rng, dY, L, Z, beta, Sigma, prior, cross=None):
        seen.update(dY=dY, L=L, Z=Z, prior=prior)
        return real(rng, dY, L, Z, beta, Sigma, prior, cross)

    monkeypatch.setattr(bc, "kls_sweep", keep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.bayes_vecm(
            V,
            NAMES,
            lags=2,
            rank=2,
            trend="rc",
            space_center=ref["center"],
            space_tau=ref["tau"],
            shrink=ref["shrink"],
            coef_prior_var=ref["coef_var"],
            sigma_scale=ref["scale"],
            sigma_df=6,
            **SHORT,
        )
    close(seen["prior"]["S0"], ref["scale"])
    assert seen["prior"]["df"] == 6
    # K = 3 series and four rows of beta: a Metropolis step may keep the old
    # beta, so look for a generator that accepts
    for _ in range(50):
        noise = _NoNoise()
        noise._rng = np.random.default_rng(_)
        beta, alpha, Gamma, _s = real(
            noise,
            seen["dY"],
            seen["L"],
            seen["Z"],
            np.array(ref["beta"]),
            np.array(ref["scale"]),
            seen["prior"],
        )
        close(Gamma, ref["Gamma"], 1e-8, 1e-11)
        if np.allclose(alpha @ beta.T, ref["Pi"], rtol=1e-6):
            break
    close(alpha @ beta.T, ref["Pi"], 1e-8, 1e-11)


# -- a factor model on the series as they are ----------------------------------------------
def test_factor_model_without_standardising_is_the_model_of_the_given_series():
    """The standardised model is compared with bvartools in
    test_bayes_macro_parity.py."""
    v = ["y1", "y2", "y3", "x1"]
    Z = (D[v] - D[v].mean()) / D[v].std(ddof=1)
    a = fit_(sp.bayes_dfm, D[v], horizon=2)
    b = fit_(sp.bayes_dfm, Z, standardize=False, horizon=2)
    close(a.draws, b.draws, 1e-9, 1e-12)


# -- the arguments of the chain -----------------------------------------------------------------
CHAINS = {
    "vecm": (sp.bayes_vecm, (V, NAMES), {}),
    "vecm_linear": (sp.bayes_vecm, (V, NAMES), dict(prior="linear")),
    "garch": (sp.bayes_garch, ("r1", X), dict(dist="t")),
    "ucm": (sp.bayes_ucm, (D["q"].iloc[:80],), dict(cycle="ar1")),
    "ucm_sv": (sp.bayes_ucm, (D["q"].iloc[:80],), dict(volatility="sv")),
    "dfm": (sp.bayes_dfm, (D[["y1", "y2", "y3", "x1"]],), dict(factor_lags=2)),
}


@pytest.mark.parametrize("name", sorted(CHAINS))
def test_arguments_of_the_chain_do_not_change_the_draws(name):
    """What is kept of a chain, not what is drawn: ``thin`` keeps every second
    draw, ``chains`` puts independent chains one after the other,
    ``keep_burnin`` stores the first draws beside the others and
    ``continue_from`` goes on where a run ended."""
    fn, args, kw = CHAINS[name]

    def run(**more):
        if "continue_from" in more:
            more["burnin"] = 0  # the chain is past it
        return fit_(fn, *args, **{**kw, **more})

    base = run(draws=40)
    close(run(draws=40, keep_burnin=True).draws, base.draws, 0)
    two = run(draws=20, chains=2)
    assert len(two.draws) == 40 and len(np.unique(two.chain)) == 2
    more = run(draws=20, continue_from=run(draws=20))
    assert len(more.draws) == 40
    close(more.draws.iloc[:20], run(draws=20).draws, 0)
    thin = run(draws=20, thin=2)
    assert len(thin.draws) == 20
    if name in ("ucm_sv", "dfm", "vecm"):  # Gibbs: no tuning in the burn-in
        close(more.draws, base.draws, 1e-12, 1e-14)
