"""``sp.sdid(ci_method='placebo')`` against R ``synthdid`` and Stata ``sdid``.

Neither program prints an interval from the placebo distribution, so the
reference is composed: every placebo estimate is the program's own (one
refit per control), and the p-value and the interval are written out from
their definition.

* R ``synthdid`` 0.0.9: each refit called as ``placebo_se`` calls it
  (``_fixtures/_generate_sdid_placebo_ci_R.R``). The test and its inversion
  are coded a second time there, in base R, by searching the points where
  the p-value jumps.
* Stata ``sdid`` 2.0.2: ``vce(noinference)`` on the controls-only panel with
  each control given the treatment
  (``_fixtures/_generate_sdid_placebo_ci_Stata.do``), for ``treat=``.
  Its replicates re-estimate the noise level, as Algorithm 4 is printed;
  synthdid keeps the constants of the full fit, so the two sets differ.

Data: the Proposition 99 replica of Track A (38 controls) and a 25-control
panel; with five treated units, R's own random draws.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._placebo_inversion import invert_placebo_test

_HERE = Path(__file__).resolve().parent
_FIX = _HERE / "_fixtures"
R = json.loads((_FIX / "sdid_placebo_ci_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(_FIX / "sdid_placebo_ci_Stata.csv", keep_default_na=False)
DRAWS = json.loads((_FIX / "did_synth_R.json").read_text(encoding="utf-8"))["panel"]

DESIGNS = {
    "prop99": dict(outcome="cigsale", unit="state", time="year"),
    "one_of_five": dict(outcome="y", unit="unit", time="year"),
}
TREATED = {"prop99": ("California", 1989), "one_of_five": ("u26", 2010)}


def _data(name: str) -> pd.DataFrame:
    if name == "prop99":
        return pd.read_csv(_HERE.parent / "r_parity" / "data" / "12_sdid.csv")
    df = pd.read_csv(_FIX / "did_synth_sdid_panel.csv")
    return df[~df["unit"].isin(["u27", "u28", "u29", "u30"])].reset_index(drop=True)


@pytest.mark.parametrize("name", list(DESIGNS))
@pytest.mark.parametrize("method", ["sdid", "sc", "did"])
def test_against_r_synthdid(name, method):
    ref = R[name][method]
    unit, first = TREATED[name]
    # Row order must not matter: every control is used once.
    df = _data(name).sample(frac=1.0, random_state=3)
    for alpha, key in [(0.05, "ci_05"), (0.10, "ci_10"), (0.20, "ci_20")]:
        res = sp.sdid(
            df,
            **DESIGNS[name],
            treated_unit=unit,
            treatment_time=first,
            method=method,
            ci_method="placebo",
            n_reps=2,
            seed=0,
            alpha=alpha,
        )
        np.testing.assert_allclose(res.ci, ref[key], rtol=1e-6)
        np.testing.assert_allclose(res.pvalue, ref["pvalue"], rtol=1e-12)
    np.testing.assert_allclose(res.estimate, ref["estimate"], rtol=1e-9)
    placebo = res.model_info["placebo_distribution"]["estimates"]
    np.testing.assert_allclose(
        placebo.loc[R[name]["controls"]], ref["placebo"], rtol=1e-6, atol=1e-10
    )


@pytest.mark.parametrize(
    "name,method,covariate",
    [
        *[(n, m, "") for n in DESIGNS for m in ("sdid", "sc", "did")],
        ("prop99", "sdid", "retprice"),
    ],
)
def test_treat_path_against_stata_sdid(name, method, covariate):
    ref = STATA[
        (STATA["data"] == name)
        & (STATA["method"] == method)
        & (STATA["covariates"] == covariate)
    ].set_index("unit")["estimate"]
    unit, _ = TREATED[name]
    extra = (
        dict(covariates=[covariate], covariate_method="projected") if covariate else {}
    )
    res = sp.sdid(
        _data(name),
        **DESIGNS[name],
        treat="treated",
        method=method,
        ci_method="placebo",
        n_reps=2,
        seed=0,
        **extra,
    )
    tau, placebo = ref.loc[unit], ref.drop(unit)
    np.testing.assert_allclose(res.estimate, tau, rtol=1e-6)
    ours = res.model_info["placebo_distribution"]["estimates"]
    np.testing.assert_allclose(ours.loc[placebo.index], placebo, rtol=1e-6, atol=1e-9)
    n = len(placebo)
    half = placebo.abs().nlargest(int(0.05 * (n + 1))).iloc[-1]
    np.testing.assert_allclose(res.ci, (tau - half, tau + half), rtol=1e-6)
    p = (1 + (placebo.abs() >= abs(tau)).sum()) / (n + 1)
    np.testing.assert_allclose(res.pvalue, p, rtol=1e-12)


@pytest.mark.parametrize("method", ["sdid", "sc", "did"])
def test_rule_on_the_draws_of_r_with_five_treated_units(method):
    """Several treated units: the draws of the placebo SE are the reference.

    R's 40 random subsets, whose estimates we reproduce draw for draw
    (``test_did_synth_R_parity.py``), through our inversion and R's.
    """
    draws, ref = DRAWS[method], R["five"][method]
    for alpha, key in [(0.05, "ci_05"), (0.10, "ci_10")]:
        out = invert_placebo_test(draws["estimate"], draws["placebo_theta"], alpha)
        np.testing.assert_allclose(out["ci"], ref[key], rtol=1e-8)
        np.testing.assert_allclose(out["pvalue"], ref["pvalue"], rtol=1e-12)


def test_normal_is_the_rule_of_both_programs():
    """``'normal'``, the default: estimate and jackknife SE of synthdid with
    the 1.96 of its vignette and of Stata's ``e(ATT_l)`` / ``e(ATT_r)``."""
    ref = DRAWS["sdid"]
    res = sp.sdid(
        pd.read_csv(_FIX / "did_synth_sdid_panel.csv"),
        **DESIGNS["one_of_five"],
        treated_unit=["u26", "u27", "u28", "u29", "u30"],
        treatment_time=2010,
        se_method="jackknife",
        ci_method="normal",
    )
    half = 1.959963984540054 * ref["se_jackknife"]
    np.testing.assert_allclose(
        res.ci, (ref["estimate"] - half, ref["estimate"] + half), rtol=1e-9
    )
