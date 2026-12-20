"""``sp.particle_filter`` against ``pomp::pfilter`` 6.5 (evidence grade T3).

Both are bootstrap particle filters: particles move with the transition
density, are weighted by the observation density, and are resampled
systematically. ``pomp`` resamples at every observation, which is
``ess_resample_threshold=1.0`` here; the default resamples only when the
effective sample size falls below half, which changes the Monte Carlo error
and not the target. Both settings are compared.

Two models of a stream of twelve estimates with their standard errors:

* ``gauss``: random walk with Gaussian noise (the default of
  ``sp.particle_filter``). The exact filter is the Kalman filter,
  ``sp.causal_kalman``, which ``test_causal_kalman_parity.py`` pins to R at
  1e-12; it serves as a second anchor.
* ``nonlin``: ``theta_t = 0.9 theta + 0.5 sin(theta) + N(0, 0.3^2)``,
  log-normal prior, Student-t(4) observation noise, through the three
  callables of the public function.

**Plan, written before either side was run.**

* 600 runs per side, model and setting, 500 particles, seeds
  ``1000 + 100000 k``.
* Per observation time: filtered mean, filtered standard deviation and both
  ends of the 95% interval. Margins: 0.1 posterior standard deviations for
  the mean and the interval ends, 5% for the standard deviation.
* The log-likelihood estimate (same algorithm on both sides, so its whole
  distribution is comparable): seed means within 0.25 of the run-to-run
  standard deviation, log ratio of the two standard deviations below 0.2,
  the margins of the ``sp.smc_filter`` study. The SD ratio is judged by its
  normal approximation, variance ``1 / (2 (K - 1))`` per side.
* Two one-sided Welch tests at 5%; every cell has to pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
FILES = {
    "py": "particle_filter_seed_py.json",
    "R": "particle_filter_seed_R.json",
    "design": "particle_filter_design.json",
}
PY, REF, DESIGN = (
    json.loads((_FIX / FILES[k]).read_text(encoding="utf-8"))
    for k in ("py", "R", "design")
)
K, N_PART = 600, 500
MODELS = ("gauss", "nonlin")
SETTINGS = ("always", "default")
STATS = ("mean", "sd", "lower", "upper")


def _upper(a, b):
    """Upper end of the 90% Welch interval for |mean(a) - mean(b)|, from the
    (mean, SD over runs) that the generators store."""
    (ma, sa), (mb, sb) = ((np.asarray(x[0]), np.asarray(x[1])) for x in (a, b))
    va, vb = sa**2 / K, sb**2 / K
    df = (va + vb) ** 2 / ((va**2 + vb**2) / (K - 1))
    return np.abs(ma - mb) + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


def callables(model):
    """Arguments of ``sp.particle_filter`` for a model."""
    if model == "gauss":
        g = DESIGN["gauss"]
        return dict(
            prior_mean=g["prior_mean"],
            prior_var=g["prior_var"],
            process_sd=g["process_sd"],
        )
    return dict(
        prior_sampler=lambda rng, n: rng.lognormal(-0.5, 0.5, n),
        transition_sampler=lambda p, rng: (
            0.9 * p + 0.5 * np.sin(p) + rng.normal(0.0, 0.3, p.size)
        ),
        observation_log_pdf=lambda y, p, s: stats.t.logpdf((y - p) / s, 4) - np.log(s),
    )


def test_both_sides_ran_the_plan():
    assert PY["runs"] == REF["runs"] == K
    assert PY["particles"] == REF["particles"] == N_PART


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("model", MODELS)
def test_filtered_distribution_is_equivalent_to_pomp(model, setting):
    ours, ref = PY[model][setting], REF[model]
    post_sd = np.asarray(ref["sd"][0])
    assert post_sd.size == 12
    for name in STATS:
        upper = _upper(ours[name], ref[name]) / post_sd
        limit = 0.05 if name == "sd" else 0.1
        assert upper.max() < limit, (name, np.round(upper, 4))


@pytest.mark.parametrize("model", MODELS)
def test_log_likelihood_estimates_are_equivalent_to_pomp(model):
    a, b = np.asarray(PY[model]["loglik"]), np.asarray(REF[model]["loglik"])
    assert a.size == b.size == K
    sd = b.std(ddof=1)
    moments = [(x.mean(), x.std(ddof=1)) for x in (a, b)]
    assert _upper(*moments) < 0.25 * sd
    gap = abs(np.log(a.std(ddof=1) / sd))
    assert gap + stats.norm.ppf(0.95) / np.sqrt(K - 1) < 0.2


@pytest.mark.parametrize("side", ["sp", "pomp"])
def test_gaussian_filters_are_equivalent_to_the_kalman_filter(side):
    g = DESIGN["gauss"]
    exact = sp.causal_kalman(
        g["y"],
        g["se"],
        prior_mean=g["prior_mean"],
        prior_var=g["prior_var"],
        process_var=g["process_sd"] ** 2,
    )
    runs = PY["gauss"]["default"] if side == "sp" else REF["gauss"]
    for name, truth in (("mean", exact.posterior_mean), ("sd", exact.posterior_sd)):
        m, s = (np.asarray(v) for v in runs[name])
        half = stats.t.ppf(0.95, K - 1) * s / np.sqrt(K)
        upper = (np.abs(m - truth) + half) / exact.posterior_sd
        assert upper.max() < (0.05 if name == "sd" else 0.1), name


def test_live_runs_belong_to_pomps_distribution():
    """Forty runs here: filtered means and the log-likelihood within 4.5
    Monte Carlo standard errors of pomp's means."""
    d = DESIGN["nonlin"]
    fits = [
        sp.particle_filter(
            d["y"],
            d["se"],
            n_particles=N_PART,
            ess_resample_threshold=1.0,
            random_state=31 + s,
            **callables("nonlin"),
        )
        for s in range(40)
    ]
    means = np.array([f.posterior_mean for f in fits])
    ref_mean, ref_sd = (np.asarray(v) for v in REF["nonlin"]["mean"])
    se = ref_sd * np.sqrt(1 / 40 + 1 / K)
    assert np.all(np.abs(means.mean(axis=0) - ref_mean) < 4.5 * se)
    ll = np.array([f.diagnostics["log_likelihood"] for f in fits])
    ref = np.asarray(REF["nonlin"]["loglik"])
    assert abs(ll.mean() - ref.mean()) < 4.5 * ref.std() * np.sqrt(1 / 40 + 1 / K)
