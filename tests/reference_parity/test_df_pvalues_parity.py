"""Asymptotic Dickey-Fuller p-values of ``sp.panel_unitroot(p_approx=)``.

``p_approx='asymptotic'`` inverts the limiting distribution numerically.
Checked against three facts that do not depend on the code (the exact
probability below zero without deterministic terms, the published
asymptotic critical values, a simulation) and against R ``urca`` /
``plm``, whose p-values are MacKinnon's simulation estimates of the same
distribution. Those carry simulation error of order 1e-4, so the bound on
the difference is 2e-4 and not a rounding tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.panel._df_distribution import df_tau_pvalue

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "df_pvalues_R.json").read_text(encoding="utf-8"))
PANEL = pd.read_csv(FIX / "df_pvalues_panel.csv")


def test_probability_below_zero_is_that_of_a_chi_square():
    """Without deterministic terms the numerator is ``(W(1)^2 - 1) / 2``."""
    got = float(df_tau_pvalue(0.0, "n"))
    assert got == pytest.approx(stats.chi2.cdf(1.0, 1), abs=1e-7)


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
def test_published_critical_values(trend):
    """MacKinnon's asymptotic 1 / 5 / 10 percent values, from statsmodels."""
    from statsmodels.tsa.adfvalues import mackinnoncrit

    values = mackinnoncrit(1, trend)
    np.testing.assert_allclose(
        df_tau_pvalue(values, trend), [0.01, 0.05, 0.1], atol=3e-5
    )


@pytest.mark.parametrize("trend", ["n", "c"])
def test_simulated_distribution(trend):
    """4 standard errors of 20,000 draws, plus 0.002 for T = 500."""
    rng = np.random.default_rng(12)
    reps, T = 20000, 500
    e = rng.normal(size=(reps, T)).astype(np.float32)
    w = np.cumsum(e, axis=1)
    lag, d = w[:, :-1], e[:, 1:]
    if trend == "c":
        lag = lag - lag.mean(axis=1, keepdims=True)
        d = d - d.mean(axis=1, keepdims=True)
    sxx = (lag * lag).sum(axis=1)
    rho = (lag * d).sum(axis=1) / sxx
    rss = (d * d).sum(axis=1) - rho**2 * sxx
    t = rho * np.sqrt(sxx / (rss / T))
    grid = np.array([-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    freq = (t[:, None] <= grid).mean(axis=0)
    p = df_tau_pvalue(grid, trend)
    assert np.all(np.abs(freq - p) < 4 * np.sqrt(p * (1 - p) / reps) + 0.002)


def test_monotone_and_continuous_at_the_ends_of_the_grid():
    t = np.linspace(-9, 5, 2801)
    for trend in ("n", "c", "ct"):
        p = df_tau_pvalue(t, trend)
        assert np.all(np.diff(p) >= 0) and p[0] >= 0 and p[-1] <= 1
        assert np.max(np.diff(p)) < 0.005


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
def test_against_urca_punitroot(trend):
    got = df_tau_pvalue(R["grid"], trend)
    np.testing.assert_allclose(got, R["punitroot"][trend], atol=2e-4)


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
def test_fisher_statistic_against_plm(trend):
    def fit(approx):
        return sp.panel_unitroot(
            PANEL,
            variable="y",
            id="id",
            time="t",
            test="fisher",
            trend=trend,
            lags=1,
            convention="plm",
            p_approx=approx,
        )

    ref = R["purtest"][f"{trend} MacKinnon1996"]
    new = fit("mackinnon1996")
    unit = pd.DataFrame(new.individual_stats)
    np.testing.assert_allclose(unit["t_stat"], ref["unit_t"], rtol=1e-9)
    np.testing.assert_allclose(unit["p_value"], ref["unit_p"], atol=2e-4)
    assert new.statistic == pytest.approx(ref["P"], rel=2e-3)
    assert fit("asymptotic").statistic == new.statistic
    old = R["purtest"][f"{trend} MacKinnon1994"]
    assert fit("mackinnon1994").statistic == pytest.approx(old["P"], rel=1e-9)


def test_unknown_approximation_is_refused():
    with pytest.raises(MethodIncompatibility, match="p_approx"):
        sp.panel_unitroot(
            PANEL, variable="y", id="id", time="t", test="fisher", p_approx="exact"
        )
