"""DiD option values against Stata 18 and R that no comparison had used:
``did_imputation(hetby=)``, clusters of several units (R and Stata differ, see
``parity=``), and ``jwdid``'s ``method(regress | logit | poisson)``.

References: ``_fixtures/_generate_option_values_did_R.R`` (didimputation 0.5.1;
it also writes the panel) and ``_generate_option_values_did_Stata.do``
(``did_imputation``, ``jwdid`` 2.2). ``did_imputation`` alternates projections
to its ``tol()``; at 1e-10 it is within 2e-7 of the exact solution.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
TOL = 1e-6
R = json.loads((FX / "option_values_did_R.json").read_text(encoding="utf-8"))
STATA = {}
with open(FX / "option_values_did_Stata.csv", encoding="utf-8") as _fh:
    for _row in csv.DictReader(_fh):
        STATA.setdefault(_row["key"], {})[_row["coef"]] = (
            float(_row["b"]),
            float(_row["se"]),
        )
KEYS = dict(y="y", group="id", time="t", first_treat="Ei")


@pytest.fixture(scope="module")
def panel():
    d = pd.read_csv(FX / "option_values_did.csv")
    d["Ei"] = d["g"].where(d["g"] > 0)
    return d


def _close(ours, ref, tol=TOL):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=tol, atol=0
    )


@pytest.mark.parametrize(
    "key,kw",
    [
        ("hetby", {}),
        ("hetby_x", dict(controls=["x1"])),
        ("hetby_cl", dict(cluster="state", parity="stata")),
        ("hetby_x_cl", dict(controls=["x1"], cluster="state", parity="stata")),
    ],
)
def test_effects_by_group(panel, key, kw):
    fit = sp.did_imputation(panel, **KEYS, hetby="region", **kw)
    rows = fit.model_info["hetby"].set_index("region").loc[[1, 2, 3], ["att", "se"]]
    _close(rows, [STATA[key][f"tau_{k}"] for k in (1, 2, 3)])


def test_clusters_of_several_units(panel):
    # the packages weight the block means of the variance differently
    kw = dict(KEYS, cluster="state", horizon=[0, 1, 2])
    stata = sp.did_imputation(panel, **kw, parity="stata")
    _close([stata.estimate, stata.se], STATA["cl"]["tau"])
    _close(
        stata.model_info["event_study"][["att", "se"]],
        [STATA["cl_h"][f"tau{k}"] for k in range(3)],
    )
    for parity in (None, "r"):
        r = sp.did_imputation(panel, **kw, parity=parity)
        _close([r.estimate, r.se], [R["state"]["b"], R["state"]["se"]])
        es = r.model_info["event_study"]
        _close(es["att"], R["state_h"]["b"])
        _close(es["se"], R["state_h"]["se"])
    assert abs(R["state"]["se"] / STATA["cl"]["tau"][1] - 1) > 5e-4
    line = sp.did_imputation(
        panel, **KEYS, cluster="state", project=["xc"], parity="stata"
    ).model_info["project"]
    ref = STATA["cl_project"]
    _close(line[["coef", "se"]], [ref["tau_cons"], ref["tau_xc"]])


def test_clusters_of_several_units_by_the_other_names(panel):
    for parity, ref in (
        ("stata", STATA["cl"]["tau"]),
        ("r", (R["state"]["b"], R["state"]["se"])),
    ):
        fit = sp.borusyak_jaravel_spiess(panel, **KEYS, cluster="state", parity=parity)
        _close([fit.estimate, fit.se], ref)
        fit = sp.bjs(panel, **KEYS, cluster="state", parity=parity)
        _close([fit.estimate, fit.se], ref)


def test_unit_clusters_have_one_variance(panel):
    r, stata = (sp.did_imputation(panel, **KEYS, parity=p) for p in ("r", "stata"))
    assert r.se == pytest.approx(stata.se, rel=1e-13)
    _close([r.estimate, r.se], [R["unit"]["b"], R["unit"]["se"]])


OUTCOME = {"regress": "y", "logit": "yb", "poisson": "yc"}
DESIGN = {
    "timecohort": dict(hettype="timecohort"),
    "region": dict(x="i.region"),
    "never_xc": dict(x="xc", never=True),
}


@pytest.mark.parametrize("design", DESIGN)
@pytest.mark.parametrize("method", OUTCOME)
def test_jwdid_cohort_methods(panel, method, design):
    fit = sp.jwdid(
        panel,
        OUTCOME[method],
        ivar="id",
        tvar="t",
        gvar="g",
        method=method,
        **DESIGN[design],
    )
    _close([fit.estimate, fit.se], STATA[f"{method}_{design}"]["simple"])


@pytest.mark.parametrize("method", OUTCOME)
def test_etwfe_with_the_jwdid_design(panel, method):
    where = dict(group="id", time="t", first_treat="g", fe="jwdid")
    more = {} if method == "regress" else dict(family=method, ssc="stata")
    for key, kw in (
        ("timecohort", {}),
        ("never_xc", dict(xvar=["xc"], cgroup="nevertreated")),
    ):
        fit = sp.etwfe(panel, OUTCOME[method], **where, **more, **kw)
        _close([fit.estimate, fit.se], STATA[f"{method}_{key}"]["simple"])


def test_jwdid_regress_pooled_effects(panel):
    """``hettype(event)`` with ``method(regress)``: jwdid 2.2 keeps only the
    first cohort and the first period dummy. Its number is the average of the
    regression with those two; ours is the regression with all of them."""
    where = dict(ivar="id", tvar="t", gvar="g", hettype="event")
    n = panel[(panel.g > 0) & (panel.t >= panel.g)].eval("t - g").value_counts()
    n = n.sort_index()

    def average(key):
        b = [STATA[key][f"{k}{'b' * (k == 0)}.e#c.post"][0] for k in n.index]
        return np.average(b, weights=n)

    _close(average("event_two_dummies"), STATA["event_regress"]["simple"][0])
    fit = sp.jwdid(panel, "y", method="regress", **where)
    _close(fit.estimate, average("event_all_dummies"))
    default = sp.jwdid(panel, "y", **where)
    _close([default.estimate, default.se], STATA["event_reghdfe"]["simple"])
    event = fit.model_info["event_study"].sort_values("relative_time")
    ref = [STATA["event_all_dummies"][f"{k}{'b' * (k == 0)}.e#c.post"] for k in n.index]
    _close(event[["att", "se"]], ref)
