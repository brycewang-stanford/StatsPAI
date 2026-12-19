"""``sp.akm`` against R ``LeaveOutKSS`` and ``lfe`` and Stata ``reghdfe`` /
``felsdvreg``, on ``_fixtures/akm_twoway.csv`` (1,767 person-years).

References
----------
* ``_fixtures/akm_kss_R.json`` from ``_generate_akm_kss_R.R``: LeaveOutKSS
  0.1.1 (CRAN; the R translation of the MATLAB package of Kline, Saggio and
  Solvsten), ``leave_out_level = "obs"``, ``type_algorithm = "exact"``. The
  plug-in ("biased") and leave-out ("bias_corrected") variance of firm
  effects, variance of worker effects and their covariance, with and
  without a control.
* ``_fixtures/akm_twoway_R.json`` from ``_generate_akm_twoway_R.R``: lfe
  3.1.1 ``felm`` / ``compfactor`` / ``getfe``. Coefficient and standard
  error of the control, the largest connected set, the effects and the
  plug-in components.
* ``_fixtures/akm_twoway_Stata.json`` / ``.csv`` from
  ``_generate_akm_twoway_Stata.do`` (Stata 18): reghdfe 6.13.1 and
  felsdvreg 1.8.0 coefficient, standard error and saved effects.

Conventions the numbers depend on
---------------------------------
* Divisor. StatsPAI (and pytwoway) report person-year-weighted moments with
  divisor ``n``; LeaveOutKSS and R's ``var`` use ``n - 1``. Every component
  is therefore compared after multiplying ours by ``n / (n - 1)``; nothing
  else differs.
* Sample. LeaveOutKSS prunes to the leave-one-WORKER-out connected set
  (1,725 rows here); ``sp.akm(connected="leave_one_out")`` keeps the
  leave-one-OBSERVATION-out set (1,727 rows, the set pytwoway keeps, see
  ``test_akm_pytwoway_parity.py``). The comparison runs both on the rows
  LeaveOutKSS kept, which the fixture lists; on them StatsPAI drops nothing.
* The homoskedastic (Andrews et al.) correction has no deterministic R or
  Stata reference: ``lfe::bccorr`` estimates its traces from random draws.
  It is covered against pytwoway and by its analytic expectation in
  ``tests/test_akm.py``.

Tolerances
----------
LeaveOutKSS: plug-in components 1e-9 (observed 7e-11), leave-out components
1e-8 (observed 3.1e-9). StatsPAI's exact path is dense linear algebra;
LeaveOutKSS solves iteratively, and its own fitted effects agree with the
dense solution only to 3e-10, which the n leave-out solves then compound.
lfe components and effects: 1e-9 (Kaczmarz at
``lfe.eps = 1e-12``); coefficient and standard error 1e-12. reghdfe's
saved effects reproduce its own fit only to ~3e-8 even at
``tolerance(1e-14)``, so they are compared at 1e-6 absolute and the
variance components built from them at 1e-6.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
KSS = json.loads((_FIX / "akm_kss_R.json").read_text(encoding="utf-8"))
LFE = json.loads((_FIX / "akm_twoway_R.json").read_text(encoding="utf-8"))
ST = json.loads((_FIX / "akm_twoway_Stata.json").read_text(encoding="utf-8"))

_KEYS = {
    "var_psi": "variance_firm_effects",
    "cov": "covariance_firm_person_effects",
    "var_alpha": "variance_person_effects",
}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(_FIX / "akm_twoway.csv")


def _akm(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sample notes; asserted separately
        return sp.akm(*args, **kwargs)


def test_fixture_versions():
    assert KSS["versions"]["LeaveOutKSS"] == "0.1.1"
    assert KSS["settings"] == {"leave_out_level": "obs", "type_algorithm": "exact"}
    assert LFE["versions"]["lfe"] == "3.1.1"


# --------------------------------------------------------------------------
# Kline-Saggio-Solvsten leave-out components: R LeaveOutKSS
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "block, covariates", [("no_controls", None), ("with_x", ["x"])]
)
def test_kss_and_plugin_components_match_leaveoutkss(data, block, covariates):
    ref = KSS[block]
    sample = data.iloc[KSS["no_controls"]["rows"]]
    fit = _akm(
        sample,
        "lnw",
        "worker",
        "firm",
        covariates=covariates,
        variance="kss",
        leverage="exact",
    )
    n = fit.nobs
    assert n == ref["n"] == 1725  # nothing dropped on LeaveOutKSS's sample
    assert fit.sample["n_firms"] == ref["sample_info"]["n_firms"]
    assert fit.sample["n_movers"] == ref["sample_info"]["n_movers"]
    scale = n / (n - 1)  # divisor n here, n - 1 in the reference
    dec = fit.decomposition
    for ours, theirs in _KEYS.items():
        np.testing.assert_allclose(
            dec.loc[ours, "plugin"] * scale, ref["biased"][theirs], rtol=1e-9
        )
        np.testing.assert_allclose(
            dec.loc[ours, "kss"] * scale, ref["bias_corrected"][theirs], rtol=1e-8
        )
    # the correlation is free of the divisor
    for col, key in (("plugin", "biased"), ("kss", "bias_corrected")):
        corr = dec.loc["cov", col] / np.sqrt(
            dec.loc["var_psi", col] * dec.loc["var_alpha", col]
        )
        np.testing.assert_allclose(
            corr, ref[key]["correlation_firm_person_effects"], rtol=1e-8
        )


def test_leaveoutkss_effects_match_up_to_normalisation(data):
    ref = KSS["no_controls"]
    sample = data.iloc[ref["rows"]]
    fit = _akm(sample, "lnw", "worker", "firm", variance="kss", leverage="exact")
    d = fit.data
    assert (d.index.to_numpy() == np.array(ref["rows"])).all()
    # the sum alpha_i + psi_j is identified; each part up to one constant
    np.testing.assert_allclose(
        (d["alpha"] + d["psi"]).to_numpy(),
        np.array(ref["pe"]) + np.array(ref["fe"]),
        atol=1e-8,
    )
    shift = d["psi"].to_numpy() - np.array(ref["fe"])
    assert np.ptp(shift) < 1e-8


def test_leave_one_worker_out_set_is_inside_the_observation_set(data):
    """Why the default samples differ by two rows (1,727 against 1,725)."""
    fit = _akm(data, "lnw", "worker", "firm", variance="kss", leverage="exact")
    assert fit.nobs == 1727
    assert set(KSS["no_controls"]["rows"]) < set(fit.data.index)


# --------------------------------------------------------------------------
# Two-way fit, connected sets and plug-in components: R lfe
# --------------------------------------------------------------------------


def test_coefficient_and_se_match_lfe_and_stata_on_all_rows(data):
    fit = _akm(
        data,
        "lnw",
        "worker",
        "firm",
        covariates=["x"],
        variance="none",
        connected="all",
    )
    assert fit.nobs == LFE["all"]["N"] == ST["felsdvreg"]["N"]
    b, se = float(fit.params["x"]), float(fit.std_errors["x"])
    for ref in (LFE["all"], ST["reghdfe2"], ST["felsdvreg"]):
        assert b == pytest.approx(ref["b"], rel=1e-12)
        assert se == pytest.approx(ref["se"], rel=1e-12)


@pytest.mark.parametrize("spec, covariates", [("x", ["x"]), ("none", None)])
def test_largest_set_and_plugin_components_match_lfe(data, spec, covariates):
    ref = LFE["largest"][spec]
    fit = _akm(
        data,
        "lnw",
        "worker",
        "firm",
        covariates=covariates,
        variance="plugin",
        connected="largest",
    )
    n = fit.nobs
    assert n == ref["N"] == LFE["components"]["1"]
    assert fit.sample["dropped"]["not_connected"] == LFE["components"]["2"]
    dec = fit.decomposition["plugin"]
    for key in ("var_alpha", "var_psi", "cov"):
        np.testing.assert_allclose(dec[key] * n / (n - 1), ref[key], rtol=1e-9)
    np.testing.assert_allclose(dec["var_resid"], ref["rss"] / n, rtol=1e-10)
    if covariates:
        assert float(fit.params["x"]) == pytest.approx(ref["b"], rel=1e-12)
        assert float(fit.std_errors["x"]) == pytest.approx(ref["se"], rel=1e-12)
        d = fit.data
        assert (d.index.to_numpy() == np.array(ref["rows"])).all()
        np.testing.assert_allclose(
            (d["alpha"] + d["psi"]).to_numpy(),
            np.array(ref["alpha_i"]) + np.array(ref["psi_j"]),
            atol=1e-9,
        )


# --------------------------------------------------------------------------
# Saved effects of Stata reghdfe
# --------------------------------------------------------------------------


def test_effects_and_plugin_components_match_reghdfe_saved_effects(data):
    """reghdfe fits every non-singleton row, so the match is on
    ``connected="all"``, inside the large connected set (felsdvreg group 1)."""
    s = pd.read_csv(_FIX / "akm_twoway_Stata.csv")
    assert (s["worker"].to_numpy() == data["worker"].to_numpy()).all()
    fit = _akm(
        data,
        "lnw",
        "worker",
        "firm",
        covariates=["x"],
        variance="none",
        connected="all",
    )
    d = fit.data
    ref = s.loc[d.index]
    keep = ((ref["s2"] == 1) & (ref["fel_g"] == 1)).to_numpy()
    assert keep.sum() == 1732
    total = (d["alpha"] + d["psi"]).to_numpy()[keep]
    theirs = (ref["wfe2"] + ref["ffe2"]).to_numpy()[keep]
    # reghdfe splits the constant off; the sum is identified up to it
    np.testing.assert_allclose(total - total.mean(), theirs - theirs.mean(), atol=1e-6)
    ours = np.cov(d["alpha"].to_numpy()[keep], d["psi"].to_numpy()[keep])
    stata = np.cov(ref["wfe2"].to_numpy()[keep], ref["ffe2"].to_numpy()[keep])
    np.testing.assert_allclose(ours, stata, rtol=1e-6)
