"""Fitted tails, portfolio programmes and historical tail rules against R.

Reference: ``_fixtures/_generate_parts_m1_risk.R``. The fits maximise the
likelihood of the packages' densities (fGarch, GeneralizedHyperbolic, ghyp,
gld) with Newton steps at the end, and the tail means are integrals of those
densities, so both sides hold the optimum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
WEIGHTS = [0.3, 0.25, 0.2, 0.15, 0.1]
LAWS = ["std", "sstd", "ged", "sged", "ghyp", "hyp", "nig", "vg"]


@pytest.fixture(scope="module")
def ref():
    text = (FIX / "parts_m1_risk_R.json").read_text(encoding="utf-8")
    return json.loads(text)


@pytest.fixture(scope="module")
def r():
    return pd.read_csv(FIX / "risk_tail_returns.csv")["r"]


@pytest.fixture(scope="module")
def X():
    return pd.read_csv(FIX / "portfolio_returns.csv").iloc[:, :5]


def close(value, reference, rtol=1e-6, atol=1e-12):
    np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol)


@pytest.mark.parametrize("law", LAWS + ["gld", "gld_rs"])
def test_value_at_risk_of_a_fitted_law(ref, r, law):
    gld = {"gld": "fmkl", "gld_rs": "rs"}
    want = ref["gld"][gld[law]] if law in gld else ref["fit"][law]
    for k, alpha in enumerate((0.01, 0.05)):
        fit = sp.value_at_risk(r, alpha, law)
        close(fit.fit.loglik, want["loglik"], 1e-12)
        close([fit.var, fit.es], [want["var"][k], want["es"][k]])


def test_compare_distributions_bic_order_and_symmetry_test(ref, r):
    from scipy.stats import chi2

    names = ["std", "ged", "sstd", "sged", "hyp", "nig"]
    comp = sp.compare_distributions(
        r, names, criterion="bic", symmetric=True, alpha=0.01
    )
    keys = {**{n: n for n in names}, "hyp (symmetric)": "hyp0"}
    keys["nig (symmetric)"] = "nig0"
    fits = pd.DataFrame(ref["fit"]).T
    bic = -2 * fits["loglik"].astype(float) + fits["k"].astype(float) * np.log(len(r))
    table = comp.table.set_index("dist")
    assert [keys[n] for n in table.index] == bic[list(keys.values())].sort_values(
        kind="stable"
    ).index.tolist()
    for name, key in keys.items():
        close(table.loc[name, "bic"], bic[key], 1e-11)
        close(table.loc[name, "var_0.01"], ref["fit"][key]["var"][0])
        close(table.loc[name, "es_0.01"], ref["fit"][key]["es"][0])
    for law in ("hyp", "nig"):
        lr = 2 * (ref["fit"][law]["loglik"] - ref["fit"][law + "0"]["loglik"])
        close(table.loc[law, "p_symmetric"], chi2.sf(lr, 1), 1e-6)


def test_rolling_var_with_a_law_refitted_on_each_window(ref, r):
    fit = sp.rolling_var(r[:305], 300, 0.05, "fit", dist="std", refit_every=2)
    close(fit.forecasts["var"], ref["roll"]["var"])
    close(fit.forecasts["es"], ref["roll"]["es"])


def test_portfolio_weights_are_the_risk_of_the_combined_return(ref, X):
    want = ref["weighted"]
    fit = sp.value_at_risk(X, 0.05, portfolio_weights=WEIGHTS)
    close([fit.var, fit.es], [want["hist"], want["hist_es"]], 1e-12)
    fit = sp.value_at_risk(X, 0.05, "normal", portfolio_weights=WEIGHTS)
    close([fit.var, fit.es], want["normal"], 1e-12)
    path = sp.rolling_var(X, 100, 0.05, portfolio_weights=WEIGHTS)
    close(path.forecasts["var"], want["roll"], 1e-12)


def test_historical_es_beyond_the_quantile_matches_performanceanalytics(ref, X):
    want = ref["hist_es"]
    table = sp.performance_measures(X, es_rule="strict").table
    close(-table.loc["es_historical"], want["assets"], 1e-12)
    single = sp.portfolio_risk(
        WEIGHTS, X, measure="es", method="historical", es_rule="strict"
    )
    close(-single.risk, want["single"], 1e-12)
    # the component version leaves out the scenario at the quantile
    fit = sp.portfolio_risk(
        WEIGHTS, X, measure="es", method="historical", es_rule="strict", type=1
    )
    close(fit.risk, want["component"]["es"], 1e-12)
    close(fit.table["percent"], want["component"]["pct"], 1e-12)
    close(fit.table["component"].sum(), fit.risk, 1e-12)


def test_historical_var_components_of_r_do_not_add_up(ref, X):
    # the reason they have no counterpart here
    want = ref["hist_var"]
    assert abs(sum(want["contribution"])) < 0.51 * want["var"]
    fit = sp.portfolio_risk(WEIGHTS, X, measure="var", method="historical")
    close(fit.table["component"].sum(), fit.risk, 1e-12)


def test_risk_parity_matches_the_log_barrier_root_and_frapo(ref, X):
    w = sp.portfolio_optimize(X, "risk_parity").weights
    close(w, ref["parity"]["newton"], 1e-10)
    # FRAPO's interior point stops 2e-6 away from the root of its own problem
    close(ref["parity"]["frapo"], ref["parity"]["newton"], 1e-5)


def test_minimum_tail_dependence_matches_quadprog_and_frapo(ref, X):
    w = sp.portfolio_optimize(X, "min_tail_dependence").weights
    close(w, ref["mtd"]["weights"], 1e-10)
    close(ref["mtd"]["frapo"], ref["mtd"]["weights"], 1e-5)


def test_cvar_programmes_match_glpk(ref, X):
    fit = sp.portfolio_optimize(X, "min_cvar")
    close(fit.weights, ref["cvar"]["min"]["weights"], 1e-9, 1e-12)
    close(fit.weights, ref["cvar"]["pa"], 1e-9, 1e-12)  # PortfolioAnalytics
    close(fit.cvar, ref["cvar"]["min"]["value"], 1e-10)
    fit = sp.portfolio_optimize(X, "max_return", max_cvar=0.018)
    close(fit.weights, ref["cvar"]["limit"]["weights"], 1e-7, 1e-10)
    close(fit.expected_return, ref["cvar"]["limit"]["value"], 1e-9)


def test_quadratic_utility_matches_quadprog(ref, X):
    fit = sp.portfolio_optimize(X, "max_utility", risk_aversion=4)
    close(fit.weights, ref["utility"]["weights"], 1e-9, 1e-12)
