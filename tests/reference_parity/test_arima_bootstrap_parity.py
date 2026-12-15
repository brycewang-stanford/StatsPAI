"""``sp.arima_bootstrap`` in distribution: against ``TSA::arima.boot`` (pure
autoregression) and direct simulation with ``stats::arima`` in R.

Fixture: ``_fixtures/_generate_arima_bootstrap.R``, 3000 series each.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "arima_bootstrap_r.json").read_text("utf-8")
)
N_BOOT = 300


def _fit(key):
    y = np.array(REF["data"][key])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if key == "ar":
            return sp.arima(y, order=(1, 0, 0)), ["ar.L1", "const", "sigma2"]
        if key == "arma":
            return sp.arima(y, order=(1, 0, 1)), ["ar.L1", "ma.L1", "const", "sigma2"]
        fit = sp.arima(y, order=(0, 0, 1), seasonal_order=(1, 0, 0, 4), trend="n")
        return fit, ["ma.L1", "ar.S.L4", "sigma2"]


def _same_distribution(draws, ref, cols):
    """Two-sample z statistics of the mean, the standard deviation and the
    shares below R's quantiles: simulation error only. The limit, 4, holds
    for 20 statistics with probability 0.999."""
    b, big = len(draws), ref["B"]
    both = np.sqrt(1 / b + 1 / big)
    x, sd = draws[cols].to_numpy(), np.array(ref["sd"])
    assert np.abs((x.mean(0) - ref["mean"]) / (sd * both)).max() < 4
    # the standard deviation has relative error sqrt((kurtosis - 1) / 4 n); the
    # kurtosis of these draws is at most 5
    assert np.abs((x.std(0, ddof=1) / sd - 1) / both).max() < 4
    for key, p in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95)):
        share = (x < np.array(ref[key])).mean(0)
        assert np.abs((share - p) / (np.sqrt(p * (1 - p)) * both)).max() < 4


def test_pure_autoregression_matches_tsa():
    fit, cols = _fit("ar")
    ref = REF["tsa"]["normal"]
    boot = sp.arima_bootstrap(fit, N_BOOT, seed=11)
    assert boot.n_failed == 0
    _same_distribution(boot.draws, ref, cols)


def test_resampled_residuals_match_tsa_up_to_centring():
    # TSA resamples the residuals as they are. Their mean here is not zero
    # (the series starts far out), which moves the level of its series by
    # mean(e) / (1 - phi); sp.arima_bootstrap centres them
    fit, cols = _fit("ar")
    ref = dict(REF["tsa"]["residual"])
    boot = sp.arima_bootstrap(fit, N_BOOT, errors="residual", seed=12)
    filt = fit._model.filter_results
    e = filt.standardized_forecasts_error[0] * np.sqrt(fit.sigma2)
    shift = e.mean() / (1 - fit.params["ar.L1"])
    level = REF["tsa"]["est"][1]
    assert shift < -0.5
    assert shift == pytest.approx(ref["mean"][1] - level, abs=0.1)
    draws = boot.draws.copy()
    draws["const"] += shift
    _same_distribution(draws, ref, cols)


@pytest.mark.parametrize("key", ["arma", "seasonal"])
def test_stationary_bootstrap_equals_direct_simulation_in_r(key):
    fit, cols = _fit(key)
    ref = REF["direct"][key]
    # two optimisers on a flat maximum: far below the simulation error
    np.testing.assert_allclose(fit.params[cols], ref["est"], rtol=5e-5)
    _same_distribution(sp.arima_bootstrap(fit, N_BOOT, seed=13).draws, ref, cols)


def test_conditional_bootstrap_equals_direct_simulation_in_r():
    fit, cols = _fit("ar")
    boot = sp.arima_bootstrap(fit, N_BOOT, start="conditional", seed=14)
    _same_distribution(boot.draws, REF["direct"]["conditional_ar"], cols)
