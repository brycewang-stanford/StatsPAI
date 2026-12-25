"""Options of the limited dependent variable models, against Stata 18.

Variance estimators (``oim``, ``opg``, ``robust``, ``cluster``), marginal
effects at the means and at given values, frequency and sampling weights, and
the equation options of the extended regressions that no comparison had used:
110 fits, every coefficient and standard error. The Stata side is
``_fixtures/_generate_option_gaps_ldv_Stata.do``.

A coefficient close to zero has no relative accuracy, so a coefficient is
compared relative to the larger of itself and its standard error. ``gnbreg``
is where that matters: Stata stops with a score of 2e-5, ours is 1e-12.
"""

from __future__ import annotations

import pathlib
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "option_gaps_ldv.csv")
STATA = pd.read_csv(FIX / "option_gaps_ldv_Stata.csv").query("coef != 'ERROR'")
X = ["x1", "x2"]

VCE: Dict[str, Dict[str, str]] = {
    "oim": {},
    "robust": {"vce": "robust"},
    "cluster": {"vce": "cluster", "cluster": "g"},
}
ROBUST: Dict[str, Dict[str, str]] = {
    "oim": {},
    "robust": {"robust": "robust"},
    "cluster": {"cluster": "g"},
    "opg": {"robust": "opg"},
}
SELECTION = {"select": "sel", "z": ["x1", "x2", "z"]}
IV = {"endog": "w", "instruments": "z"}
TIGHT = {"tol": 1e-12}

#: model -> fit with the keywords of one variance estimator
BY_VCE: Dict[str, Callable[..., Any]] = {
    "tobit": lambda **k: sp.tobit(DATA, "tob", X, ll=0, **k),
    "heckman": lambda **k: sp.heckman(DATA, "ysel", X, method="mle", **SELECTION, **k),
    "heckprobit": lambda **k: sp.heckprobit(DATA, "bsel", X, **SELECTION, **k),
    "hetprobit": lambda **k: sp.hetprobit(DATA, "bin", X, het="x2", **k),
    "hetprobitnc": lambda **k: sp.hetprobit(
        DATA, "bin", X, het="x2", noconstant=True, **k
    ),
    "hetregress": lambda **k: sp.hetregress(DATA, "yc", X, het="x2", **k),
    "ivprobit": lambda **k: sp.ivprobit(DATA, "ivb", X, **IV, **k),
    "ivtobit": lambda **k: sp.ivtobit(DATA, "ivt", X, ll=0, **IV, **k),
    "tnbreg": lambda **k: sp.tnbreg(DATA, "pos", X, ll=0, **k),
    "tpoisson": lambda **k: sp.tpoisson(DATA, "pos", X, ll=0, **k),
    "intreg": lambda **k: sp.intreg(DATA, "lo", "hi", X, **k),
    "etpoisson": lambda **k: sp.etpoisson(DATA, "ycnt", "x1", "bin2", ["x1", "z"], **k),
    "slogit": lambda **k: sp.slogit("cat ~ x1 + x2", DATA, **TIGHT, **k),
    "gnbreg": lambda **k: sp.gnbreg("cnt ~ x1 + x2", DATA, lnalpha=["x2"], **k),
}
BY_ROBUST: Dict[str, Callable[..., Any]] = {
    "probit": lambda **k: sp.probit("bin ~ x1 + x2", DATA, **TIGHT, **k),
    "logit": lambda **k: sp.logit("bin ~ x1 + x2", DATA, **TIGHT, **k),
    "cloglog": lambda **k: sp.cloglog("bin ~ x1 + x2", DATA, **TIGHT, **k),
    "ologit": lambda **k: sp.ologit("ord ~ x1 + x2", DATA, **TIGHT, **k),
    "oprobit": lambda **k: sp.oprobit("ord ~ x1 + x2", DATA, **TIGHT, **k),
    "clogit": lambda **k: sp.clogit("bin ~ x1 + x2", DATA, group="g", **TIGHT, **k),
    "betareg": lambda **k: sp.betareg(DATA, "prop", X, ["x2"], **TIGHT, **k),
    "biprobit": lambda **k: sp.biprobit(
        DATA, "bin", "bin2", X, ["x1", "z"], **TIGHT, **k
    ),
    "fracreglogit": lambda **k: sp.fracreg(DATA, "prop", X, "logit", **TIGHT, **k),
    "fracregprobit": lambda **k: sp.fracreg(DATA, "prop", X, "probit", **TIGHT, **k),
}
#: extended regressions: outcome with weights, outcome with a treatment
ERM = {
    "eregress": ("yc", "yb"),
    "eprobit": ("bin", "bin"),
    "eoprobit": ("ord", "ord"),
    "eintreg": ("lo + hi", "lo + hi"),
}
ERM_OPTIONS: Dict[str, Dict[str, Any]] = {
    "kindprobit": {"endogenous": "wb ~ x1 + z", "endogenous_kind": "probit"},
    "kindoprobit": {"endogenous": "wo ~ x1 + z", "endogenous_kind": "oprobit"},
    "nomain": {"endogenous": "w ~ x1 + z", "nomain": True},
    "entreat": {"entreat": "wb ~ x1 + z"},
    "nointeract": {"entreat": "wb ~ x1 + z", "interact": False},
    "pocorr": {"entreat": "wb ~ x1 + z", "pocorrelation": True},
    "nocuts": {"entreat": "wb ~ x1 + z", "cuts_interact": False},
    "neither": {"entreat": "wb ~ x1 + z", "interact": False},
}
WEIGHTS = {
    "fw": {"weights": "fw", "weights_as": "frequency"},
    "pw": {"weights": "pw", "weights_as": "sampling"},
}


def fit(key: str) -> Any:
    model, how = key.split("_")
    if model in ERM:
        entry, (plain, treated) = getattr(sp, model), ERM[model]
        if how in WEIGHTS:
            more = {"endogenous": "w ~ x1 + z", **WEIGHTS[how]}
            return entry(f"{plain} ~ x1 + x2", DATA, **more)
        more = dict(ERM_OPTIONS[how])
        if key == "eoprobit_nointeract":  # Stata: nointeract without nocutsinteract
            more["cuts_interact"] = True
        return entry(f"{treated} ~ x1", DATA, **more)
    if how in WEIGHTS:
        return BY_VCE[model](**WEIGHTS[how])
    return (
        BY_VCE[model](**VCE[how])
        if model in BY_VCE
        else BY_ROBUST[model](**ROBUST[how])
    )


def table(res: Any) -> pd.DataFrame:
    """Estimates and standard errors, with Stata's transformed parameters."""
    out = pd.DataFrame({"b": res.params, "se": res.std_errors}).astype(float)
    if "sigma" in out.index:
        s, se = out.loc["sigma"]
        out.loc["var"] = [s**2, 2 * s * se]
        out.loc["lnsigma"] = [np.log(s), se / s]
    if "rho" in out.index:
        r, se = out.loc["rho"]
        out.loc["athrho"] = [np.arctanh(r), se / (1 - r**2)]
    return out


MARGINS = [k for k in STATA["key"].unique() if k.endswith(("_mean", "_at", "_average"))]
SKIP = {"bipr_fw", "bipr_pw"}  # sp.biprobit has no weights
FITS = [k for k in STATA["key"].unique() if k not in MARGINS and k not in SKIP]


@pytest.mark.parametrize("key", FITS)
def test_every_coefficient_and_standard_error(key):
    ours = table(fit(key)).to_numpy()
    theirs = STATA[(STATA["key"] == key) & (STATA["se"] > 0)]
    assert len(theirs) >= 2
    for row in theirs.itertuples():
        scale = np.array([max(abs(row.b), row.se), row.se])
        gap = np.abs(ours - [row.b, row.se]) / scale
        nearest = ours[gap.max(axis=1).argmin()]
        np.testing.assert_allclose(
            nearest / scale,
            [row.b, row.se] / scale,
            rtol=0,
            atol=1e-6,
            err_msg=row.coef,
        )


@pytest.mark.parametrize("key", MARGINS)
def test_marginal_effects(key):
    model, how = key.split("_")
    more = {"at_values": {"x1": 0.5, "x2": -0.25}} if how == "at" else {}
    res = BY_ROBUST[model](marginal_effects=how, **more)
    got = res.model_info["marginal_effects"]
    want = STATA[STATA["key"] == key].set_index("coef")
    np.testing.assert_allclose(got["dy/dx"][X], want["b"][X], rtol=1e-8)


@pytest.mark.parametrize(
    "key,more",
    [
        ("eoprobit_entreat", {}),
        ("eoprobit_nointeract", {"interact": False, "cuts_interact": True}),
        ("eoprobit_nocuts", {"cuts_interact": False}),
        ("eoprobit_neither", {"interact": False, "cuts_interact": False}),
    ],
)
def test_eoprobit_interactions_by_name(key, more):
    """Stata's ``nointeract`` and ``nocutsinteract``, one by one and together."""
    res = sp.eoprobit("ord ~ x1", DATA, entreat="wb ~ x1 + z", **more)
    want = STATA[(STATA["key"] == key) & (STATA["se"] > 0)].copy()
    names = want["coef"].str.replace("0b.wb", "0.wb", regex=False)
    names = names.str.replace("#c.", "#", regex=False)
    assert set(names) == set(res.params.index)
    ours = table(res).loc[names]
    np.testing.assert_allclose(ours["b"], want["b"], rtol=1e-6)
    np.testing.assert_allclose(ours["se"], want["se"], rtol=1e-6)
