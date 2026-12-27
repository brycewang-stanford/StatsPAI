"""``sp.did_imputation`` and ``sp.gardner_did``: options against R and Stata.

A panel with holes, missing outcomes and covariates, 17 unequal clusters and
weights that vary within a unit (``_generate_opt27_did_panel.R``), and the
options in the combinations people use.

* ``_generate_opt27_did_imputation_R.R``: did2s 1.2.1 and didimputation 0.5.1,
  both on fixest with ``fixef.tol = 3e-12``. The two cluster bootstraps are
  replayed there on the draws recorded in ``opt27_did_draws.json``.
* ``_generate_opt27_did_imputation_Stata.do``: Stata 18 ``did_imputation`` for
  what didimputation does not have.

Three errors were found with these data. ``balanced=True`` removed the units it
leaves out altogether, untreated rows included, where ``hbalance`` keeps them
in the model of Y(0) and in the pre-trend regression: effects were 5-10% off
and the leads up to 200%. ``vce='bootstrap'`` refitted the two-way model
whatever ``fe=``, ``unit_covariates=`` or ``time_covariates=`` said. And
``sp.gardner_did(fe=)`` kept treated rows whose fixed effect no untreated row
identifies, with an effect of zero; did2s leaves them out.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_did_imputation_R.json").read_text(encoding="utf-8"))
STATA = {}
with open(FX / "opt27_did_imputation_Stata.csv", encoding="utf-8") as _fh:
    for _row in csv.DictReader(_fh):
        STATA.setdefault(_row["key"], {})[_row["coef"]] = (
            float(_row["b"]),
            float(_row["se"]),
        )
#: R: both sides solve the first stage, fixest to 3e-12 (seen: 2e-10).
#: did_imputation takes its fixed effects from reghdfe at 1e-8, which it does
#: not let the caller change (seen: 5e-8).
TOL_R, TOL_STATA = 1e-8, 1e-6


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FX / "opt27_did_panel.csv")


def _close(ours, ref, tol):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=tol, atol=0
    )


def _two_stage(panel, **options):
    return sp.did_2stage(panel, "y", cluster=options.pop("cluster", "state"), **options)


COHORT = dict(group="id", time="year", first_treat="g")
DUMMY = dict(treat="d", fe=["id", "year"])


@pytest.mark.parametrize("form", ["cohort", "dummy"])
@pytest.mark.parametrize(
    "key,options",
    [
        ("plain", {}),
        ("x", dict(controls=["x1"])),
        ("xw", dict(controls=["x1"], weights="wt")),
        ("xw_unit", dict(controls=["x1"], weights="wt", cluster="id")),
    ],
)
def test_two_stage_effect(panel, form, key, options):
    where = COHORT if form == "cohort" else DUMMY
    ref = R["did2s"][key]
    fit = _two_stage(panel, **where, **options, crit_dist="t")
    _close(
        [fit.estimate, fit.se, *fit.ci],
        [ref["b"][0], ref["se"][0], ref["lo"][0], ref["hi"][0]],
        TOL_R,
    )
    # the p-value is 1e-29: its relative error is that of t times t^2
    _close(np.log(fit.pvalue), np.log(ref["p"][0]), TOL_R)
    assert fit.n_obs == ref["n"]
    normal = _two_stage(panel, **where, **options, crit_dist="normal")
    assert (normal.estimate, normal.se) == (fit.estimate, fit.se)
    none = _two_stage(panel, **where, **options, vce="none")
    assert none.estimate == fit.estimate and np.isnan(none.se)


def test_two_stage_event_study(panel):
    ref = R["did2s"]["es"]
    own = _two_stage(
        panel, **COHORT, weights="w", event_study=True, horizon=list(range(-7, 6))
    ).detail
    d = panel.assign(k=panel.rel + 100)
    general = _two_stage(d, **DUMMY, weights="w", second_stage=["ib1.k"]).detail
    for table, names in ((own, ["att", "se"]), (general, ["estimate", "se"])):
        _close(table[names], np.column_stack([ref["b"], ref["se"]]), TOL_R)


def test_two_stage_fixed_effects_and_terms(panel):
    ref = R["did2s"]["cells"]
    fit = _two_stage(
        panel, treat="d", fe=["id", "region#year"], controls=["x1"], weights="wt"
    )
    _close([fit.estimate, fit.se], [ref["b"][0], ref["se"][0]], TOL_R)
    ref = R["did2s"]["two_terms"]
    fit = _two_stage(
        panel, **DUMMY, controls=["x1"], second_stage=["d", "x1"], cluster="id"
    )
    _close(
        fit.detail[["estimate", "se"]], np.column_stack([ref["b"], ref["se"]]), TOL_R
    )


def test_two_stage_drops_what_the_first_stage_cannot_predict(panel):
    ref = R["did2s"]["lost"]
    with pytest.warns(UserWarning, match="dropped 13 of 365 treated"):
        fit = _two_stage(panel, treat="d", fe=["id", "state#year"])
    _close([fit.estimate, fit.se], [ref["b"][0], ref["se"][0]], TOL_R)
    assert fit.n_obs == ref["n"] == 1343 - fit.model_info["n_obs_unidentified_dropped"]
    alone = panel.assign(own=panel.d * (panel.id * 10000 + panel.year))
    with pytest.raises(DataInsufficient, match="no effect is identified"):
        _two_stage(alone, treat="d", fe=["own"])


def _imputation(panel, **options):
    return sp.did_imputation(panel, "y", "id", "year", "g", cluster="state", **options)


@pytest.mark.parametrize(
    "key,options",
    [
        ("plain", {}),
        ("x", dict(controls=["x1"])),
        ("x_h", dict(controls=["x1"], horizon=[0, 1, 2, 3], pretrends=3)),
        ("cells", dict(controls=["x1"], fe=["id", "region#year"])),
    ],
)
def test_imputation_against_didimputation(panel, key, options):
    ref = R["didimputation"][key]
    fit = _imputation(panel, **options)
    if "horizon" in options:
        # didimputation leaves the leads' degrees of freedom to fixest, whose
        # factor counts other nested effects than Stata; the leads are held to
        # Stata below, estimates here
        table = fit.model_info["event_study"]
        _close(table["att"], ref["b"], TOL_R)
        post = (table["relative_time"] >= 0).to_numpy()
        _close(table["se"][post], np.asarray(ref["se"])[post], TOL_R)
    else:
        _close([fit.estimate, fit.se], [ref["b"][0], ref["se"][0]], TOL_R)


CASES = {
    "x": dict(controls=["x1"]),
    "xw_h": dict(controls=["x1"], weights="wt", horizon=[0, 1, 2, 3], pretrends=3),
    "balanced": dict(horizon=[0, 1, 2], pretrends=2, balanced=True),
    "balanced_xw": dict(
        horizon=[0, 1, 2], pretrends=2, balanced=True, controls=["x1"], weights="w"
    ),
    "shift": dict(shift=1, horizon=[0, 1, 2, 3], pretrends=2),
    "shift_xw": dict(shift=1, controls=["x1"], weights="w"),
    "minn": dict(horizon=list(range(6)), pretrends=2, min_n=30, weights="wt"),
    "cells": dict(fe=["id", "region#year"], controls=["x1"], weights="wt"),
    "cells_auto": dict(fe=["id", "state#year"], autosample=True, weights="wt"),
    "timecontrols": dict(
        time_covariates=["xc"], controls=["x1"], weights="wt", horizon=[0, 1, 2]
    ),
    "project": dict(project=["xc", "region"], weights="wt"),
    "hetby": dict(hetby="region", controls=["x1"], weights="wt"),
}


@pytest.mark.parametrize("key", CASES)
def test_imputation_against_stata(panel, key):
    ref = dict(STATA[key])
    fit = _imputation(panel, parity="stata", **CASES[key])
    info = fit.model_info
    n_stata, _ = ref.pop("N")
    ours = {}
    if "tau" in ref:
        ours["tau"] = (fit.estimate, fit.se)
        assert fit.n_obs == n_stata
    if "horizon" in CASES[key]:
        for row in info["event_study"].itertuples():
            k = int(row.relative_time)
            ours[f"tau{k}" if k >= 0 else f"pre{-k}"] = (row.att, row.se)
    if "pre_F" in ref:
        test = info["pretrend_test"]
        ours["pre_F"] = (test["f_statistic"], test["f_pvalue"])
    if "hetby" in info:
        for row in info["hetby"].itertuples():
            ours[f"tau_{row.region}"] = (row.att, row.se)
    if "project" in info:
        for row in info["project"].itertuples():
            ours[f"tau_{row.term.lstrip('_')}"] = (row.coef, row.se)
    if "x1" in ref:
        _close(info["beta_controls"]["x1"], ref.pop("x1")[0], TOL_STATA)
    # Stata prints 0 for a horizon below minn()
    kept = {k: v for k, v in ref.items() if v != (0.0, 0.0)}
    assert set(ours) == set(kept)
    for name, value in kept.items():
        _close(ours[name], value, TOL_STATA)


def test_minn_counts_effective_observations(panel):
    dropped = [k for k in range(6) if STATA["minn"][f"tau{k}"] == (0.0, 0.0)]
    assert dropped == [3, 4, 5]
    plain = _imputation(panel, horizon=list(range(6)))
    count = plain.model_info["event_study"].set_index("relative_time")["n_obs"]
    assert count[3] > 30  # more than 30 rows, fewer than 30 effective ones


def test_saved_weights_and_residuals(panel):
    ref = pd.read_csv(FX / "opt27_did_imputation_weights_Stata.csv")
    ref = ref.rename(columns={"w": "stata_w", "e": "stata_e"})
    fit = _imputation(
        panel, controls=["x1"], weights="wt", save_weights=True, save_residuals=True
    )
    ours = panel.assign(
        ours_w=fit.model_info["estimation_weights"],
        ours_e=fit.model_info["residuals"],
    ).merge(ref, on=["id", "year"])
    assert len(ours) == len(ref) == fit.n_obs
    # Stata's weights go on top of the estimation weights, which it scales to
    # mean one over the rows it was given; ours are the product
    total = ours["stata_w"] * ours["wt"]
    total /= total[ours["d"] == 1].sum()
    np.testing.assert_allclose(ours["ours_w"], total, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        ours["ours_w"] @ ours["y"], STATA["save"]["tau"][0], rtol=TOL_STATA
    )
    e = ours[ours["d"] == 0]
    np.testing.assert_allclose(e["ours_e"], e["stata_e"], rtol=0, atol=1e-7)
    assert ours.loc[ours["d"] == 1, "ours_e"].isna().all()


def test_in_sample_leads_are_did2s(panel):
    """did2s averages the first-stage residuals of the pre-treatment rows."""
    fit = _imputation(
        panel, weights="w", horizon=list(range(-7, 6)), pretrend_method="in-sample"
    )
    _close(fit.model_info["event_study"]["att"], R["did2s"]["es"]["b"], TOL_R)


def test_bootstraps_replayed_in_r(panel):
    """The standard deviation of the estimates R gets on the same draws."""
    ref = R["bootstrap"]
    run = dict(n_boot=25, boot_seed=11, vce="bootstrap", controls=["x1"])
    _close(_two_stage(panel, **COHORT, weights="wt", **run).se, ref["sd"][0], TOL_R)
    fe = dict(fe=["id", "region#year"])
    fit = _imputation(panel, **fe, **run)
    _close(fit.se, ref["sd"][1], TOL_R)
    run.pop("vce")
    assert _imputation(panel, **fe, se_method="bootstrap", **run).se == fit.se
    # 17 clusters: se_method='auto' takes the bootstrap, and only then
    assert _imputation(panel, **fe, se_method="auto", **run).se == fit.se
    unit = dict(y="y", group="id", time="year", first_treat="g", **fe)
    many = sp.did_imputation(panel, se_method="auto", controls=["x1"], **unit)
    assert many.se == sp.did_imputation(panel, controls=["x1"], **unit).se
    analytic = _imputation(panel, controls=["x1"], se_method="analytic")
    _close(analytic.se, R["didimputation"]["x"]["se"][0], TOL_R)


def test_balanced_needs_weights_constant_in_time(panel):
    """Stata refuses it as well."""
    with pytest.raises(MethodIncompatibility, match="vary over time"):
        _imputation(panel, horizon=[0, 1, 2], balanced=True, weights="wt")


@pytest.mark.parametrize("column", ["y", "x1", "xc", "state", "wt", "region"])
def test_a_missing_value_removes_the_row(panel, column):
    d = panel.dropna(subset=["y", "x1"]).reset_index(drop=True)
    holes = d.copy()
    holes[column] = holes[column].astype(float)
    holes.loc[[3, 200, 777], column] = np.nan
    fewer = holes.dropna(subset=[column]).reset_index(drop=True)
    impute = dict(controls=["x1"], time_covariates=["xc"], weights="wt")
    cells = dict(fe=["id", "region#year"], controls=["x1"], weights="wt")
    calls = [
        lambda x: _imputation(x, horizon=[0, 1], **impute),
        lambda x: _imputation(x, **cells),
        lambda x: _two_stage(x, **COHORT, controls=["x1"], weights="wt"),
        lambda x: _two_stage(x, treat="d", **cells),
    ]
    used = {"xc": calls[:1], "region": [calls[1], calls[3]]}.get(column, calls)
    for call in used:
        a, b = call(holes), call(fewer)
        _close([a.estimate, a.se], [b.estimate, b.se], 1e-10)
