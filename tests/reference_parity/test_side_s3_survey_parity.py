"""Stata side of functions first compared with R: survey totals, jackknife
replicate weights, poststratification, censoring weights, regime means.

Reference: Stata 18 ``svy: total``, ``svy jackknife``, ``svy: mean`` with
``poststrata()``, ``stcox``, ``logit`` and ``regress``, and SSC ``survwgt``.
``_fixtures/_generate_side_s3_survey.do`` writes
``side_s3_survey_Stata.csv`` at 17 digits.

Tolerance 1e-9 relative; everything is linear or a likelihood that both
sides run to convergence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def S():
    d = pd.read_csv(FIX / "side_s3_survey_Stata.csv")
    return dict(zip(d["key"], d["value"]))


@pytest.fixture(scope="module")
def svy():
    d = pd.read_csv(FIX / "survey_replicate_data.csv")
    return d.assign(fpc=60)


def close(ours, ref, rtol=1e-9, atol=1e-12):
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


CLUSTER = {"strata": "stratum", "cluster": "psu"}


@pytest.mark.parametrize(
    "key, design, kw",
    [
        ("w", {}, {}),
        ("sc", CLUSTER, {}),
        ("sub", CLUSTER, {"subpop": "sub"}),
        ("fpc", {**CLUSTER, "fpc": "fpc"}, {}),
    ],
)
def test_svytotal_matches_svy_total(S, svy, key, design, kw):
    # Stata divides by simple random sampling with replacement unless an
    # fpc is declared, hence deff=
    deff = "wor" if key == "fpc" else "replace"
    d = svy.assign(sub=(svy["x2"] == 1))
    out = sp.svytotal(
        ["y", "x1"], sp.svydesign(d, weights="w", **design), deff=deff, **kw
    )
    g = lambda s: [S[f"tot.{key}.{s}.{j}"] for j in (1, 2)]  # noqa: E731
    close(out.estimate, g("b"))
    close(out.std_error, g("se"))
    close(out.ci_lower, g("lb"))
    close(out.ci_upper, g("ub"))
    assert out.dof == S[f"tot.{key}.df"]
    if key != "sub":  # no design effect for domains here
        close(out.deff, g("deff"))


@pytest.mark.parametrize("key, design", [("jkn", CLUSTER), ("jk1", {"cluster": "psu"})])
def test_as_svrepdesign_matches_survwgt_and_svy_jackknife(S, svy, key, design):
    rep = sp.as_svrepdesign(sp.svydesign(svy, weights="w", **design), mse=True)
    psu = pd.DataFrame(np.asarray(rep.repweights)).groupby(svy["psu"].to_numpy()).sum()
    want = [[S[f"{key}.{i}.{r}"] for r in range(1, 21)] for i in range(1, 21)]
    ours = psu.to_numpy()
    # the replicates are numbered differently: match them by the dropped PSU
    close(_by_dropped_psu(ours), _by_dropped_psu(np.array(want)))
    for stat, f in [("total", sp.svytotal), ("mean", sp.svymean)]:
        out = f(["y", "x1"], rep)
        close(out.estimate, [S[f"v{key}.{stat}.b.{j}"] for j in (1, 2)])
        close(out.std_error, [S[f"v{key}.{stat}.se.{j}"] for j in (1, 2)])


def _by_dropped_psu(w):
    return w[:, np.argmin(w, axis=0).argsort()]


def test_poststratify_matches_svy_mean_and_logit_cells(S):
    poll = pd.read_csv(FIX / "design2_poll.csv")
    cells = pd.read_csv(FIX / "design2_cells.csv")
    # one parameter per cell: the poststratified mean of the survey
    for y in ("score", "vote"):
        fit = sp.regress(f"{y} ~ C(pid) * C(age)", data=poll)
        close(sp.poststratify(fit, cells, count="N").estimate, S[f"post.{y}"])
    fit = sp.logit("vote ~ C(pid) + C(age)", data=poll)
    out = sp.poststratify(fit, cells, count="N", by="region")
    close(out.estimate, S["post.logit.all"])
    for r in cells["region"].unique():
        close(out.table.loc[f"region={r}", "estimate"], S[f"post.logit.{r}"])


@pytest.mark.parametrize("stabilize, key", [(False, "u"), (True, "s")])
def test_ipcw_matches_stcox_baseline_hazard(S, stabilize, key):
    d = pd.read_csv(FIX / "teffects_surv.csv")
    out = sp.ipcw(
        d,
        time="time",
        event="event",
        censor_covariates=["z1", "z2"],
        method="cox_ph",
        stabilize=stabilize,
        truncate=None,
    )
    close(out.weights, [S[f"ipcw.{key}.{i}"] for i in range(1, len(d) + 1)])


IPW = dict(id="id", time="time", treatment="A", outcome="Y", baseline=["B"])
GF = {**IPW, "time_varying": ["L"]}
REGIMES = {"always_treat": 1, "never_treat": 0}


def test_longitudinal_analyze_matches_logit_and_regress(S):
    d = pd.read_csv(FIX / "long_ipw.csv")
    g = pd.read_csv(FIX / "long_tv.csv")
    for regime, s in REGIMES.items():
        out = sp.longitudinal_analyze(d, regime=regime, **IPW)
        close([out.estimate, out.se], [S[f"ipw.{s}.b"], S[f"ipw.{s}.se"]])
        # g-formula: point estimate only, its standard error is a bootstrap
        close(sp.longitudinal_analyze(g, regime=regime, **GF).estimate, S[f"gf.{s}"])


def test_longitudinal_contrast_matches_logit_and_regress(S):
    kw = dict(regime_a="always_treat", regime_b="never_treat")
    d = pd.read_csv(FIX / "long_ipw.csv")
    out = sp.longitudinal_contrast(d, **kw, **IPW)
    close([out["contrast"], out["se"]], [S["ipw.d.b"], S["ipw.d.se"]])
    g = pd.read_csv(FIX / "long_tv.csv")
    close(sp.longitudinal_contrast(g, **kw, **GF)["contrast"], S["gf.1"] - S["gf.0"])
