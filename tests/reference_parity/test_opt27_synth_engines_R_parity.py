"""Engines behind ``sp.synth(method=)`` and ``sp.geolift(method=)`` that no
earlier test compared with another program.

California, Proposition 99 (the panel that ships with StatsPAI). No R package
for these is installed or exists, so the references are composed from standard
commands: ``lm`` (fdid), ``quadprog::solve.QP`` (penalized, demeaned, detrended,
penscm), ``glmnet`` (sparse), ``KFAS`` with ``optim`` (bsts). The forward
difference-in-differences numbers are also those printed for Stata ``fdid`` in
the preprint of its authors [@greathouse2024fdid]. The posterior of the Bayesian
method is checked against numerical integration.

Fixture: ``_fixtures/_generate_opt27_synth_engines.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
HERE = Path(__file__).parent
PANEL = HERE.parents[1] / "src/statspai/datasets/data/california_prop99.csv"
R = json.loads(
    (HERE / "_fixtures/opt27_synth_engines_R.json").read_text(encoding="utf-8")
)
W = dict(
    outcome="cigsale",
    unit="state",
    time="year",
    treated_unit="California",
    treatment_time=1989,
)


@pytest.fixture(scope="module")
def panel():
    d = pd.read_csv(PANEL)  # the years are stored as floats
    return d.assign(year=d.year.round().astype(int))


def _only(panel, donors):
    return panel[panel.state.isin([*donors, "California"])]


def _weights(fit):
    w = fit.model_info["weights"]
    return dict(zip(w.unit, w.weight)) if isinstance(w, pd.DataFrame) else w


def _same_fit(fit, want, rtol=1e-9, atol=1e-9):
    np.testing.assert_allclose(fit.estimate, want["att"], rtol=rtol)
    got = _weights(fit)
    names = list(want["w"])
    np.testing.assert_allclose(
        [got.get(k, 0.0) for k in names], [want["w"][k] for k in names], atol=atol
    )


# --- forward difference-in-differences ----------------------------------------------


def test_fdid_is_the_published_stata_output(panel):
    """Without a constant in the search it kept one donor and gave -26.65."""
    fit = sp.synth(panel, method="fdid", placebo=False, **W)
    m = fit.model_info
    assert m["selected_donors"] == ["Montana", "Colorado", "Nevada", "Connecticut"]
    assert round(fit.estimate, 5) == -13.64671
    assert round(fit.se, 5) == 0.46016
    assert [round(x, 5) for x in fit.ci] == [-14.54861, -12.74481]
    # their RMSE has T0 - 1 = 18 in the denominator
    assert round(m["pre_rmspe"] * np.sqrt(19 / 18), 3) == 1.282
    y = panel[(panel.state == "California") & (panel.year < 1989)].cigsale
    assert round(1 - m["pre_rmspe"] ** 2 / np.var(y), 3) == 0.988


def test_fdid_forward_and_best_subset(panel):
    want = R["fdid"]
    fit = sp.synth(panel, method="fdid", placebo=True, **W)
    assert fit.model_info["selected_donors"] == want["donors"]
    np.testing.assert_allclose(fit.estimate, want["att"], rtol=1e-12)
    np.testing.assert_allclose(fit.detail["effect"], want["effect"], rtol=1e-10)
    np.testing.assert_allclose(
        fit.model_info["pre_rmspe"], want["pre_rmspe"], rtol=1e-12
    )
    pl = fit.model_info["placebo_results"].set_index("unit")["att"]
    np.testing.assert_allclose(
        pl.to_numpy(), [want["placebo_att"][s] for s in pl.index], rtol=1e-9
    )
    se = sp.synth(panel, method="fdid", placebo=False, **W).se
    np.testing.assert_allclose(se, want["se"], rtol=1e-12)

    small, best = _only(panel, R["small"]), R["fdid_best"]
    fit = sp.synth(small, method="fdid", placebo=False, **W)  # the same four donors
    from statspai.synth.fdid import fdid

    full = fdid(small, method="best_subset", placebo=False, **W)
    assert sorted(full.model_info["selected_donors"]) == sorted(best["donors"])
    np.testing.assert_allclose(full.estimate, best["att"], rtol=1e-12)
    np.testing.assert_allclose(fit.estimate, best["att"], rtol=1e-12)


def test_fdid_does_not_depend_on_the_level_of_the_treated_unit(panel):
    """The constant absorbs it; the search used to run on the raw gaps."""
    moved = panel.assign(
        cigsale=panel.cigsale + 500.0 * (panel.state == "California").astype(float)
    )
    a = sp.synth(panel, method="fdid", **W)
    b = sp.synth(moved, method="fdid", placebo=False, **W)
    np.testing.assert_allclose(b.estimate, a.estimate, rtol=1e-10)
    assert a.model_info["selected_donors"] == b.model_info["selected_donors"]


# --- quadratic programmes --------------------------------------------------------------


@pytest.mark.parametrize("i", range(3), ids=["default", "50", "2000"])
def test_penalized_is_the_ridge_programme(panel, i):
    want = R["ridge"][i]
    given = {} if i == 0 else {"penalization": float(want["lambda"])}
    fit = sp.synth(
        _only(panel, R["few"]), method="penalized", placebo=False, **given, **W
    )
    np.testing.assert_allclose(
        fit.model_info["penalization"], want["lambda"], rtol=1e-12
    )
    _same_fit(fit, want)


@pytest.mark.parametrize("method", ["demeaned", "detrended"])
def test_demeaned_and_detrended(panel, method):
    fit = sp.synth(_only(panel, R["few"]), method=method, placebo=False, **W)
    _same_fit(fit, R[method])


@pytest.mark.parametrize(
    "want", R["penscm"], ids=lambda r: f"{r['kind']}-{r['lambda']}"
)
def test_penscm_weights_at_a_given_penalty(panel, want):
    fit = sp.synth(
        _only(panel, R["few"]),
        method="penscm",
        lambda_pen=float(want["lambda"]),
        penalty_type=want["kind"],
        placebo=False,
        **W,
    )
    _same_fit(fit, want, rtol=1e-8, atol=1e-8)


# --- lasso -----------------------------------------------------------------------------


@pytest.mark.parametrize("want", R["sparse"], ids=lambda r: str(r["lambda"]))
def test_sparse_is_the_lasso(panel, want):
    """1,000 sweeps of coordinate descent gave -17.7 in place of -14.8."""
    fit = sp.synth(
        panel, method="sparse", lambda_w=float(want["lambda"]), placebo=False, **W
    )
    # glmnet stops on the change of its loss; ours solves the active set exactly
    # (optimality conditions below), glmnet's own are at 1e-6
    np.testing.assert_allclose(fit.estimate, want["att"], rtol=2e-7)
    got = _weights(fit)
    np.testing.assert_allclose(
        [got[k] for k in want["w"]], list(want["w"].values()), atol=3e-7
    )
    wide = panel.pivot(index="state", columns="year", values="cigsale")
    pre = wide.loc[:, wide.columns < 1989]
    w = pd.Series(got)
    x = pre.loc[w.index]
    g = x.to_numpy() @ (pre.loc["California"] - x.T @ w).to_numpy()
    on = w.to_numpy() != 0
    lam = want["lambda"]
    np.testing.assert_allclose(g[on], lam * np.sign(w.to_numpy()[on]), rtol=1e-7)
    assert np.all(np.abs(g[~on]) <= lam * (1 + 1e-7))


# --- structural time series ---------------------------------------------------------------


@pytest.mark.parametrize("want", R["bsts"], ids=["level-3", "level-8", "trend-3"])
def test_bsts_likelihood_and_forecast(panel, want):
    fit = sp.synth(
        _only(panel, want["donors"]),
        method="bsts",
        model="local_linear_trend" if want["trend"] else "local_level",
        n_simulations=20000,
        seed=1,
        **W,
    )
    m = fit.model_info
    y = panel[(panel.state == "California") & (panel.year < 1989)].cigsale
    unit = float(np.std(y))
    sd = [m["sigma_obs"] / unit, m["sigma_level"] / unit]
    sd += [m["sigma_slope"] / unit] if want["trend"] else []
    # A scale that belongs at zero: any value below 1e-4 gives the same likelihood.
    pairs = [(a, b) for a, b in zip([*sd, m["sigma_beta"]], want["sd"]) if b > 1e-5]
    assert len(pairs) >= len(want["sd"]) - 1
    assert all(a < 1e-4 for a, b in zip(sd, want["sd"]) if b <= 1e-5)
    np.testing.assert_allclose(*zip(*pairs), rtol=1e-6)
    np.testing.assert_allclose(
        [m["regression_coefficients"][k] for k in want["donors"]],
        want["beta"],
        rtol=1e-6,
        atol=1e-9,
    )
    # The forecast is simulated: five standard errors of 20,000 draws.
    draws = m["posterior_draws"]
    z = (draws.mean(0) - want["counterfactual"]) / want["sd_post"] * np.sqrt(20000)
    assert np.abs(z).max() < 5
    ratio = draws.std(0, ddof=1) / want["sd_post"]
    assert np.abs(ratio - 1).max() < 5 / np.sqrt(2 * 20000)


# --- Bayesian ------------------------------------------------------------------------------


def test_bayesian_posterior_against_integration(panel):
    """Three donors: uniform prior on the simplex, InverseGamma(1, 1) on sigma
    in units of the treated unit's standard deviation, integrated on a grid."""
    donors = ["Colorado", "Connecticut", "Montana"]
    fit = sp.synth(
        _only(panel, donors),
        method="bayesian",
        n_iter=22000,
        n_warmup=2000,
        n_chains=2,
        seed=1,
        **W,
    )
    wide = panel.pivot(index="state", columns="year", values="cigsale")
    pre = wide.columns < 1989
    y, x = wide.loc["California"].to_numpy(), wide.loc[donors].to_numpy()
    unit = np.std(y[pre])
    k = 300
    a, b = np.meshgrid((np.arange(k) + 0.5) / k, (np.arange(k) + 0.5) / k)
    inside = a + b <= 1.0
    w = np.stack([a[inside], b[inside], 1.0 - a[inside] - b[inside]])
    ssr = (((y[pre][:, None] - x[:, pre].T @ w) / unit) ** 2).sum(0)
    x_sig = np.linspace(np.log(0.02), np.log(3.0), 400)[:, None]  # log sigma
    log_p = -(pre.sum() + 1) * x_sig - np.exp(-x_sig) - ssr / 2 * np.exp(-2 * x_sig)
    p = np.exp(log_p - log_p.max()).sum(0)
    p /= p.sum()
    att = (y[~pre][:, None] - x[:, ~pre].T @ w).mean(0)
    mean = float(p @ att)
    sd = float(np.sqrt(p @ (att - mean) ** 2))
    # 20,000 kept draws, autocorrelated: 0.05 sd is about five standard errors
    assert abs(fit.estimate - mean) < 0.05 * sd
    assert abs(fit.se / sd - 1.0) < 0.05
