"""Seasonal component of sp.causal_impact(method="bsts") against R
CausalImpact 1.4.1 / bsts 0.9.11 (``nseasons``, ``season.duration``) and
against its own posterior computed without sampling (2026-12-24).

* the season's prior constants and, for fixed standard deviations, the
  log-likelihood bsts records (1e-9);
* the block draw of level and season against the dense Gaussian posterior;
* the posterior of the three standard deviations and the coefficients by
  quadrature: the averages of the 20 StatsPAI runs and of the 20 bsts runs both
  have to sit on it;
* seed-replication equivalence with R under the protocol of
  ``_fixtures/_generate_causal_impact_bsts_py.py``. One quantity exceeds the
  margin (``EXCEEDED``), so the seasonal model is not graded T3 as a whole.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_impact import _bsts as B
from statspai.causal_impact import _bsts_seasonal as S
from statspai.exceptions import MethodIncompatibility

from .test_causal_impact_bsts import DELTA, FIX, _bounds, _close, _json_side

#: case -> (first post row, seasons, periods per season)
CASES = {"sea7": (85, 7, 1), "sea4d3": (73, 4, 3)}


def _setup(case):
    d = pd.read_csv(FIX / f"ci_bsts_{case}.csv")
    n0 = CASES[case][0] - 1
    pre = np.arange(len(d)) < n0
    cols = [c for c in d.columns if c != "t"]
    Z = np.column_stack([B.standardize(d[c].to_numpy(), pre)[0] for c in cols])
    X = None if len(cols) == 1 else np.column_stack([np.ones(len(d)), Z[:, 1:]])
    return d, Z[:n0, 0], X, B.priors(Z[:n0, 0], X, 0.01)


def _season_rows(n, seasons, dur):
    """The effect at each date as a linear map of the ``seasons - 1`` initial
    effects and the innovations of the seasons begun later."""
    k = seasons - 1
    later = (n - 1) // dur
    G = np.zeros((k + later, k + later))
    G[:k, :k] = np.eye(k)
    for j in range(later):
        G[k + j] = -G[j : j + k].sum(axis=0)
        G[k + j, k + j] = 1.0
    rows = G[k - 1 + np.arange(n) // dur]
    return rows[:, :k], rows[:, k:]


@pytest.fixture(scope="module")
def pins():
    return json.loads((FIX / "ci_bsts_season_pins_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", list(CASES))
def test_season_prior_is_the_one_r_builds(pins, case):
    _, _, _, pr = _setup(case)
    r = pins[case]["season"]
    sdy = pr["sdy"]
    _close(
        [S.SEASON_SIGMA_GUESS * sdy, S.SEASON_PRIOR_DF, sdy, sdy],
        [r["guess"], r["df"], r["upper"], r["sigma"]],
    )
    assert np.all(np.asarray(r["mu"]) == 0)


def test_log_likelihood_matches_bsts(pins):
    """sea4d3 has no controls, so bsts's draws of the three standard
    deviations determine the log-likelihood it records."""
    p = pins["sea4d3"]
    _, y, _, pr = _setup("sea4d3")
    _, s, dur = CASES["sea4d3"]
    ll = S.kernels()["loglik"]
    a1, p1 = p["initial"]["mu"], p["initial"]["sigma"] ** 2
    draws = zip(p["sigma_obs"], p["sigma_level"], p["season"]["draws"])
    ours = [
        ll(y, so**2, sl**2, ss**2, s, dur, a1, p1, pr["sdy"] ** 2)
        for so, sl, ss in draws
    ]
    _close(ours, p["loglik"])


@pytest.mark.parametrize("seasons, dur", [(4, 3), (2, 1), (7, 1)])
def test_block_draw_has_the_dense_gaussian_posterior(seasons, dur):
    n, n_post, reps = 17, 5, 40_000
    N = n + n_post
    so2, sl2, ss2, a1, p1, pg = 0.3, 0.05, 0.1, 0.4, 0.8, 0.9
    rng = np.random.default_rng(5)
    z = rng.normal(size=n)
    i = np.arange(N)
    first, new = _season_rows(N, seasons, dur)
    cov_level = p1 + sl2 * np.minimum.outer(i, i)
    cov_season = pg * first @ first.T + ss2 * new @ new.T
    zero = np.zeros((N, N))
    prior = np.block([[cov_level, zero], [zero, cov_season]])
    H = np.hstack([np.eye(n, N), np.eye(n, N)])
    V = H @ prior @ H.T + so2 * np.eye(n)
    gain = np.linalg.solve(V, H @ prior).T
    mean0 = np.r_[np.full(N, a1), np.zeros(N)]
    mean = mean0 + gain @ (z - H @ mean0)
    cov = prior - gain @ H @ prior
    draw = S.kernels()["draw"]
    out = np.empty((reps, 2 * N))
    for r in range(reps):
        level, season, _, _ = draw(
            rng, z, so2, sl2, ss2, seasons, dur, a1, p1, pg, n_post
        )
        out[r] = np.r_[level, season]
    sd = np.sqrt(np.diag(cov))
    assert np.max(np.abs(out.mean(0) - mean) / sd) * np.sqrt(reps) < 5
    # Monte Carlo sd of a sample covariance: sqrt((c_ii c_jj + c_ij^2) / reps)
    se = np.sqrt((np.outer(sd, sd) ** 2 + cov**2) / reps)
    assert np.max(np.abs(np.cov(out.T) - cov) / se) < 6


def _exact_posterior(case, grid=(24, 24, 60)):
    """Posterior means and sds of the sigmas and means of the coefficients by
    the trapezoid rule on the logs of the sigmas (states and coefficients
    integrated out; every inclusion probability is 1 in these cases)."""
    t0, s, dur = CASES[case]
    _, y, X, pr = _setup(case)
    n = t0 - 1
    i = np.arange(n)
    first, new = _season_rows(n, s, dur)
    base = pr["initial_sd"] ** 2 * np.ones((n, n))
    base += pr["sdy"] ** 2 * first @ first.T
    noise = np.eye(n)
    if X is not None:
        assert np.all(pr["inclusion"] == 1)
        XO = X[:n] @ np.linalg.inv(pr["omega"])
        noise = noise + XO @ X[:n].T
    walk, shocks = np.minimum.outer(i, i).astype(float), new @ new.T
    resid = y - pr["initial_mean"]
    axes = [
        np.linspace(np.log(0.15), np.log(0.8), grid[0]),
        np.linspace(np.log(0.004), np.log(0.03), grid[1]),
        np.linspace(np.log(1e-4), np.log(pr["sdy"]), grid[2]),
    ]

    def log_prior(ls, df, guess):  # 1/sigma^2 ~ Gamma(df/2, df guess^2/2)
        return -df * ls - 0.5 * df * guess**2 * np.exp(-2 * ls)

    logp = np.empty(grid)
    beta = np.zeros(grid + (0 if X is None else X.shape[1],))
    ss2 = np.exp(2 * axes[2])
    for a, lo in enumerate(axes[0]):
        for b, ll in enumerate(axes[1]):
            V = base + np.exp(2 * lo) * noise + np.exp(2 * ll) * walk
            C = np.linalg.cholesky(V + ss2[:, None, None] * shocks)
            w = np.linalg.solve(C, np.broadcast_to(resid[:, None], (grid[2], n, 1)))
            logp[a, b] = (
                -np.log(np.diagonal(C, axis1=1, axis2=2)).sum(1)
                - 0.5 * (w[..., 0] ** 2).sum(1)
                + log_prior(lo, pr["obs_df"], pr["obs_sigma_guess"])
                + log_prior(ll, pr["level_df"], pr["level_sigma_guess"])
                + log_prior(axes[2], S.SEASON_PRIOR_DF, S.SEASON_SIGMA_GUESS)
            )
            if X is not None:
                al = np.linalg.solve(np.swapaxes(C, 1, 2), w)[..., 0]
                beta[a, b] = np.exp(2 * lo) * al @ XO
    P = np.exp(logp - logp.max())
    P /= P.sum()
    for ax in range(3):  # no posterior mass at the edges of the grid
        side = np.moveaxis(P, ax, 0)
        assert side[0].sum() < 1e-6 and side[-1].sum() < 1e-6
    out = {}
    for ax, name in enumerate(("sigma_obs", "sigma_level", "sigma_season")):
        w = np.moveaxis(P, ax, 0).sum(axis=(1, 2))
        m = float(w @ np.exp(axes[ax]))
        out[name] = (m, float(np.sqrt(w @ np.exp(2 * axes[ax]) - m * m)))
    for j in range(1, beta.shape[-1]):
        out[f"beta[x{j}]"] = (float((P * beta[..., j]).sum()), np.nan)
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_both_samplers_sit_on_the_exact_posterior(case):
    exact = _exact_posterior(case)
    for side in ("py", "R"):
        mean, sd = _json_side(f"ci_bsts_{case}_{side}.json")
        for name, (m, s) in exact.items():
            runs = mean[name]
            z = (runs.mean() - m) / (runs.std(ddof=1) / np.sqrt(len(runs)))
            assert abs(z) < 3.5, (side, name, z)
            if np.isfinite(s):
                assert abs(np.log(sd[name].mean() / s)) < 0.05, (side, name)


#: Bounds over the margin, kept as found: the runs mix slowly in sigma_season
#: on both sides (between-run sd 0.17 posterior sd), which 20 runs of 10000
#: iterations cannot resolve to 0.1. The gap itself is 0.05 posterior sd and
#: both averages are within a standard error of the exact posterior mean.
EXCEEDED = {"sea7": ["sigma_season"]}


@pytest.mark.parametrize("case", list(CASES))
def test_posterior_is_equivalent_to_r(case):
    upper, upper_sd = _bounds(case, "R")
    out = EXCEEDED.get(case, [])
    assert (upper[out] >= DELTA).all()
    rest = upper.drop(out)
    assert rest.max() < DELTA, rest.round(4).to_dict()
    assert upper_sd.max() < DELTA, upper_sd.round(4).to_dict()


def test_seasonal_output_and_the_model_without_it():
    d = pd.read_csv(FIX / "ci_bsts_sea7.csv")
    kw = dict(y="y", time="t", intervention_time=85, covariates=["x1", "x2"], seed=3)
    res = sp.causal_impact(d, n_seasons=7, **kw)
    ref_mean, ref_sd = _json_side("ci_bsts_sea7_R.json")
    gap = abs(res.estimate - ref_mean["abs_effect"].mean())
    assert gap < 0.5 * ref_sd["abs_effect"].mean()
    # effects of a cycle sum to about zero, and the residual sd is smaller
    # than in the model without the season the data have
    cycle = res.detail["season"].rolling(7).sum().dropna()
    assert cycle.abs().max() < 0.1 * res.detail["season"].abs().max() * 7
    plain = sp.causal_impact(d, **kw)
    assert res.model_info["sigma_obs"] < plain.model_info["sigma_obs"]
    # one season is no season: the same draws
    one = sp.causal_impact(d, n_seasons=1, **kw)
    assert one.estimate == plain.estimate and one.se == plain.se
    assert "season" not in plain.detail


@pytest.mark.parametrize(
    "kw",
    [
        {"n_seasons": 0},
        {"n_seasons": 7.5},
        {"n_seasons": True},
        {"season_duration": 3},
        {"n_seasons": 7, "season_duration": 0},
        {"n_seasons": 12, "season_duration": 10},
    ],
)
def test_unusable_seasons_are_refused(kw):
    d = pd.read_csv(FIX / "ci_bsts_sea7.csv")
    with pytest.raises(MethodIncompatibility):
        sp.causal_impact(d, y="y", time="t", intervention_time=85, **kw)
