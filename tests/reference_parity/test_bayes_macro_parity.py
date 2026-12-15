"""P20 Bayesian time-series models against R, within Monte Carlo error.

Fixture: ``_fixtures/bayes_macro_R.json`` from ``_generate_bayes_macro_R.R``
(R 4.5.2, bvartools 0.3.0, bayesGARCH 2.2.0) on the simulated series of
``_generate_bayes_macro_data.py`` and the DEM/GBP returns shipped with
bayesGARCH. The same model and prior on both sides; the tolerance is four
times the Monte Carlo standard error of the difference unless stated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.mcmc._results import posterior_table

HERE = Path(__file__).parent / "_fixtures"
REF = json.loads((HERE / "bayes_macro_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(HERE / "bayes_macro_data.csv")
pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.ConvergenceWarning"
)


def _mcse(x: np.ndarray) -> float:
    tab, _ = posterior_table(pd.DataFrame({"x": x}), np.zeros(len(x), int), 1, 0.95)
    return float(tab["mcse"].iloc[0])


def _close(rows, got: dict, mcse: dict, k: float = 4.0) -> None:
    for r in rows:
        tol = k * np.hypot(r["mcse"], mcse[r["name"]])
        assert abs(got[r["name"]] - r["mean"]) < tol, (r["name"], got[r["name"]], r)


def _coef(fit) -> tuple:
    got, se = {}, {}
    for i, r in enumerate(fit.coef_names):
        for j, e in enumerate(fit.var_names):
            x = fit.coef_draws[:, i, j]
            got[f"{r}|{e}"], se[f"{r}|{e}"] = float(x.mean()), _mcse(x)
    return got, se


def test_ssvs_var_matches_bvartools() -> None:
    fit = sp.bvar(DATA[["a", "b"]], lags=2, prior="ssvs", sigma_df=4, sigma_scale=1.0,
                  draws=12000, burnin=1000, seed=3)  # fmt: skip
    got, se = _coef(fit)
    _close(REF["ssvs"], got, se)
    # inclusion: our MCSE is taken as R's scaled to our 12000 draws (R ran
    # 60000). Lag 1 and lag 2 of `a` in the equation of `b` are close
    # substitutes that a chain rarely swaps: R kept lag 1 in every draw, we
    # leave it out in about 0.3% of ours; hence 0.005 more.
    for r in REF["ssvs_inclusion"]:
        name, e = r["name"].split("|")
        tol = 4 * r["mcse"] * np.sqrt(1 + 60000 / 12000) + 0.005
        assert abs(fit.inclusion.loc[name, e] - r["mean"]) < tol, r
    sg = fit.sigma_draws
    for r, x in zip(REF["ssvs_sigma"], (sg[:, 0, 0], sg[:, 0, 1], sg[:, 1, 1])):
        assert abs(x.mean() - r["mean"]) < 4 * np.hypot(r["mcse"], _mcse(x)), r


def test_var_with_stochastic_volatility_matches_bvartools() -> None:
    fit = sp.bvar(DATA[["a", "b"]], lags=1, prior="normal-wishart", prior_mean=0,
                  coef_prior_var=1.0, volatility="sv", draws=8000, burnin=1500, seed=1,
                  volatility_prior=dict(initial_mean=0.0, initial_var=10.0, shape=3.0,
                                        scale=0.02, covariance_var=1.0))  # fmt: skip
    got, se = _coef(fit)
    _close(REF["sv_coef"], got, se)
    # bvartools draws the log variances with the seven-component mixture of
    # Kim, Shephard and Chib, an approximation; we draw them exactly. The
    # standard deviations by date agree to 0.15 posterior sd (largest gap
    # 0.10, at the first date).
    for r in REF["sv_sd"]:
        t, e = r["name"].split("|")
        assert abs(fit.volatility.iloc[int(t) - 1][e] - r["mean"]) < 0.15 * r["sd"], r


def test_dynamic_factor_model_matches_bvartools() -> None:
    fit = sp.bayes_dfm(DATA, [f"x{j}" for j in range(1, 7)], loading_prior=(0, 10),
                       coef_prior=(0, 1), idiosyncratic_prior=(5, 4),
                       factor_var_prior=(5, 4), initial="zero", draws=8000,
                       burnin=1000, seed=1)  # fmt: skip
    _close(REF["dfm"], fit.params.to_dict(), fit.table["mcse"].to_dict())
    for r in REF["dfm_factor"]:
        t = int(r["name"]) - 1
        assert (
            abs(fit.states["f1"].iloc[t] - r["mean"]) < 0.05 * r["sd"] + 4 * r["mcse"]
        )


def test_vecm_prior_on_the_space_matches_bvartools() -> None:
    fit = sp.bayes_vecm(DATA, ["c1", "c2", "c3"], lags=1, rank=1, prior="space",
                        shrink=10.0, coef_prior_var=100.0, sigma_df=5.0,
                        sigma_scale=np.eye(3), draws=10000, seed=1)  # fmt: skip
    for r in REF["vecm_pi"]:
        e, c = r["name"].split("|")
        # the Gibbs draws of pi mix well (R: ESS > 25000 of 60000); our
        # MCSE taken as sd / sqrt(draws / 3)
        tol = 4 * np.hypot(r["mcse"], fit.pi_sd.loc[e, c] / np.sqrt(10000 / 3))
        assert abs(fit.pi.loc[e, c] - r["mean"]) < tol, r
    for r in REF["vecm_beta"]:
        # medians of the normalised vector: 2% of the 95% interval
        assert abs(fit.beta.loc[r["name"], "_ce1"] - r["median"]) < 0.02 * (
            r["upper"] - r["lower"]
        )


def test_garch_t_matches_bayesgarch() -> None:
    y = pd.read_csv(HERE / "bayes_garch_dem2gbp.csv")["y"].to_numpy()
    fit = sp.bayes_garch(y, p=1, q=1, mean=False, dist="t", stationary=False,
                         omega_prior=(0, 1000), arch_prior=(0, 1000), nu_prior=0.01,
                         presample="zero", draws=20000, seed=7)  # fmt: skip
    _close(REF["garch"], fit.params.to_dict(), fit.table["mcse"].to_dict())
