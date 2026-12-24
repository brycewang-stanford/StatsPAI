"""The gap to ``etwfe::emfx``'s standard errors is R's forward difference.

``marginaleffects`` differentiates the marginal effect numerically, by
default with a forward difference; ``sp.etwfe`` differentiates analytically.
``_fixtures/_generate_etwfe_richardson_R.R`` runs the same R fits once with
the default and once with ``numderiv = "richardson"``. Against the second our
standard errors agree to 1e-7, on every aggregation, weighted or not; the
first is up to a few parts per million away from both.
"""

from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(etwfe=None, etwfe_emfx=None)

_HERE = Path(__file__).parent
R = json.loads(
    (_HERE / "_fixtures" / "etwfe_richardson_R.json").read_text(encoding="utf-8")
)
_DIVORCE = json.loads(
    (_HERE / "_fixtures" / "etwfe_richardson_divorce_R.json").read_text(
        encoding="utf-8"
    )
)
R.update({f"divorce_{cg}": _DIVORCE[cg] for cg in ("notyet", "never")})
TYPES = ("simple", "group", "calendar", "event")
CGROUP = {"notyet": "notyet", "never": "nevertreated"}


@lru_cache(maxsize=None)
def _fit(app: str, cgroup: str, panel: bool) -> Any:
    kw: Dict[str, Any]
    if app == "mpdta":
        data = pd.read_csv(_HERE.parent / "r_parity" / "data" / "17_etwfe.csv")
        kw = dict(y="lemp", group="countyreal", time="year", first_treat="first_treat")
    elif app == "divorce":
        path = _HERE.parent / "fixtures" / "divorce_no_fault_panel.csv"
        data = pd.read_csv(path)
        data = data[data["always_treated"] == 0].reset_index(drop=True)
        data["nfd"] = data["nfd"].fillna(0)
        kw = dict(y="asmrs", group="stfips", time="year", first_treat="nfd")
        kw["weights"] = "weight"
    else:
        data = sp.datasets.castle_doctrine(event_time=True)
        data["gvar"] = data["gvar"].fillna(0)
        kw = dict(y="l_homicide", group="sid", time="year", first_treat="gvar")
        kw["weights"] = "popwt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.etwfe(
            data, cluster=kw["group"], cgroup=CGROUP[cgroup], panel=panel, **kw
        )


def _rows(app: str, cgroup: str, panel: bool, kind: str) -> Tuple[Any, Any]:
    kw = {} if app == "mpdta" else {"agg_weights": "unit"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.etwfe_emfx(_fit(app, cgroup, panel), type=kind, **kw)
    if kind == "simple":
        return np.array([out.estimate]), np.array([out.se])
    column = "att" if "att" in out.detail else "estimate"
    return out.detail[column].to_numpy(), out.detail["se"].to_numpy()


@pytest.mark.parametrize("panel", [True, False])
@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("cgroup", list(CGROUP))
@pytest.mark.parametrize("app", ["mpdta", "castle", "divorce"])
def test_se_is_emfx_with_a_richardson_jacobian(app, cgroup, kind, panel):
    if cgroup == "never" and not panel:
        pytest.skip("the never-treated comparison group is a panel=True option")
    ref = R[f"{app}_{cgroup}"][kind]["richardson"]
    att, se = _rows(app, cgroup, panel, kind)
    keep = slice(None)
    if kind == "event":  # emfx also lists the leads of the never-treated fit
        keep = np.asarray(ref["key"]) >= 0
    np.testing.assert_allclose(att, np.atleast_1d(ref["estimate"])[keep], rtol=1e-9)
    theirs = np.atleast_1d(np.asarray(ref["se"], dtype=float))[keep]
    np.testing.assert_allclose(se, theirs, rtol=1e-7)


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize(
    "design,kw",
    [
        ("noivar", dict(panel=False)),
        ("noivar", dict(panel=False, ssc="stata")),
        ("ivar", dict(panel=True, ssc="stata")),
    ],
)
def test_jwdid_with_and_without_ivar(design, kw, kind):
    """``panel=False`` is ``jwdid`` without ``ivar()``; with it, ``panel=True``.

    Without unit effects reghdfe counts the cohort levels in K; with them
    they are nested in the cluster and leave K. The 6e-4 between the two
    standard errors is a difference between two jwdid calls.
    """
    path = _HERE / "_fixtures" / "etwfe_jwdid_no_ivar_Stata.csv"
    ref = pd.read_csv(path, skipinitialspace=True)
    ref = ref[(ref["design"] == design) & (ref["agg"] == kind)]
    data = pd.read_csv(_HERE.parent / "r_parity" / "data" / "17_etwfe.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.etwfe(
            data,
            y="lemp",
            group="countyreal",
            time="year",
            first_treat="first_treat",
            cluster="countyreal",
            **kw,
        )
        out = sp.etwfe_emfx(fit, type=kind)
    if kind == "simple":
        att, se = np.array([out.estimate]), np.array([out.se])
    else:
        column = "att" if "att" in out.detail else "estimate"
        att, se = out.detail[column].to_numpy(), out.detail["se"].to_numpy()
    np.testing.assert_allclose(att, ref["b"], rtol=1e-9)
    np.testing.assert_allclose(se, ref["se"], rtol=1e-9)


def test_the_forward_difference_is_the_whole_gap():
    """R's default SE is farther from R's own Richardson SE than ours is."""
    ref = R["mpdta_notyet"]["simple"]
    default, exact = ref["fdforward"]["se"], ref["richardson"]["se"]
    _, se = _rows("mpdta", "notyet", False, "simple")
    assert abs(default / exact - 1) > 1e-6
    np.testing.assert_allclose(se[0] / default, exact / default, rtol=1e-8)
