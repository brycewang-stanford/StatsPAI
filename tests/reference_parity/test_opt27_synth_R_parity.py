"""Options of the synthetic-control family against R.

* ``sp.mc_synth(fixed_effects=, covariates=)``: ``MCPanel::mcnnm_fit`` run far
  past its own stopping rule. With covariates the reference is composed: the
  slopes from ``lm()`` on the untreated cells, then ``mcnnm_fit`` on the
  adjusted outcome, which is the two-step estimator ``sp.mc_synth`` documents.
* ``sp.mc_panel(max_rank=)``: ``fect(method = "ife", r = k)``. Without a penalty
  the completed matrix is the two-way model with ``k`` factors.
* ``sp.scpi(rho=, rho_max=)``: ``scpi`` 4.0.1.
* ``sp.geolift(method="augmented")`` with two markets: ``augsynth`` on the same
  two treated units (fixture ``synth_family_R.json``), with covariates too.

Fixture: ``_fixtures/_generate_opt27_synth.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"


def _read(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


R = _read("opt27_synth_R.json")
AUG = {c["name"]: c for c in _read("synth_family_R.json")["augsynth"]}
FE = {"twoway": "two-way", "unit": "unit", "time": "time", "none": "none"}


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FX / "opt27_synth_panel.csv")


@pytest.mark.parametrize("cov", [False, True], ids=["plain", "covariates"])
@pytest.mark.parametrize("fe", sorted(FE))
def test_mc_synth_fixed_effects_and_covariates(panel, fe, cov):
    treated = panel[panel.d == 1]
    fit = sp.mc_synth(
        panel,
        "y",
        "unit",
        "time",
        treated["unit"].iloc[0],
        treated["time"].min(),
        covariates=["x1", "x2"] if cov else None,
        lambda_reg=R["theta"],
        fixed_effects=FE[fe],
        placebo=False,
    )
    want = R["mc_cov" if cov else "mc"][fe]["att"]
    # both are iterative; ours stops at a relative change of 1e-10
    np.testing.assert_allclose(fit.estimate, want, rtol=1e-6)


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_mc_panel_rank_without_penalty_is_the_factor_model(rank):
    d = pd.read_csv(FX / "did_synth_mc_panel.csv")
    fit = sp.mc_panel(
        d, "y", "unit", "time", "d", lambda_reg=0, max_rank=rank, n_bootstrap=0
    )
    np.testing.assert_allclose(fit.estimate, R["ife"][f"r{rank}"]["att"], rtol=1e-8)


@pytest.mark.parametrize(
    "case", R["scpi"], ids=[f"{c['rho']}-{c['rho_max']}" for c in R["scpi"]]
)
def test_scpi_cap_on_rho(case):
    d = pd.read_csv(FX / "scpi_cleanroom_long.csv")
    fit = sp.scpi(
        d,
        "y",
        "unit",
        "time",
        "tr",
        18,
        rho=case["rho"],
        rho_max=case["rho_max"],
        u_sigma="HC4",
        sims=10,
        seed=1,
    )
    # R's weights come from a conic solver that stops near 1e-9
    np.testing.assert_allclose(fit.model_info["rho"], case["value"], rtol=1e-7)
    # the residual variances behind the interval depend on which donors rho keeps
    S = np.diag(np.asarray(fit.model_info["Sigma"], dtype=float))
    np.testing.assert_allclose(S, case["Sigma_diag"], rtol=1e-6)


LIFT = {
    "two_ridge_fixed": dict(ridge_lambda=0.5),
    "two_ridge_cv": {},
    "two_none": dict(progfunc="none"),
    "two_cov_cv": dict(covariates=["x1", "x2"]),
    "two_cov_none_fe": dict(progfunc="none", fixedeff=True, covariates=["x1", "x2"]),
}


@pytest.mark.parametrize("case", sorted(LIFT))
def test_geolift_two_markets_is_augsynth(case):
    d = pd.read_csv(FX / "synth_family_asc.csv")
    fit = sp.geolift(
        d,
        outcome="y",
        geo="unit",
        time="time",
        treated_geos=[1, 2],
        treatment_time=14,
        method="augmented",
        placebo=False,
        **LIFT[case],
    )
    np.testing.assert_allclose(fit.estimate, AUG[case]["att"], rtol=1e-8)
    w = fit.model_info["weights_dict"]
    np.testing.assert_allclose(
        [w[u] for u in AUG[case]["donors"]], AUG[case]["weights"], rtol=0, atol=1e-8
    )
