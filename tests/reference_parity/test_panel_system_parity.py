"""Error-components IV and systems of panel equations against R ``plm``.

``sp.xtivreg(inst_method=, within_instruments=, random_method=)`` and
``sp.panel_system``. Reference: plm 2.6.7, ``_fixtures/panel_system_R.json``
(generator ``_generate_panel_system_R.R``), same CSV bytes.

``plm`` with a list of formulas weights the unit means with ``T`` times the
covariance of the residual means plus the idiosyncratic covariance. The
former already contains the latter over ``T``, so it enters twice. With
plm's two matrices passed as known, the coefficients agree; the standard
errors then differ by one scalar, the residual variance plm multiplies by.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "panel_system_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "panel_ec_data.csv")
EXOG = ["x1", "x2", "w"]
SUR = {"a": ("y1", EXOG), "b": ("y2", ["x3", "x4"])}
SIM = {"a": ("y1", EXOG, ["y2"]), "b": ("y2", ["x3", "x4"], ["y1"])}


@pytest.mark.parametrize("case", sorted(R["iv"]))
def test_xtivreg_matches_plm(case):
    sample, components, instruments, parts = case.split()
    data = DATA if sample == "full" else DATA[DATA["keep"] == 1]
    exog = EXOG if components == "swar" else EXOG[:2]
    order = ["Intercept", "y2"] + exog
    fit = sp.xtivreg(
        data,
        y="y1",
        x=exog,
        endog="y2",
        instruments=["x3", "x4"],
        id="id",
        time="t",
        inst_method=instruments,
        within_instruments="x4" if parts == "3" else None,
        random_method=components,
    )
    ref = R["iv"][case]
    sigma2 = [fit.model_info["sigma_e"] ** 2, fit.model_info["sigma_u"] ** 2]
    np.testing.assert_allclose(sigma2, ref["sigma2"], rtol=1e-9)
    np.testing.assert_allclose(fit.params[order], ref["coef"], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors[order], ref["se"], rtol=1e-8)


CASES = {
    "fe": ({"a": ("y1", EXOG[:2]), "b": SUR["b"]}, {"model": "fe"}),
    "re": (SUR, {}),
    "ec3sls": (SIM, {}),
    "ec3sls_within": (SIM, {"within_instruments": "x4"}),
    "re_restricted": (
        SUR,
        {"constraints": ["[a]x1 = [b]x3", "[a]x2 + [b]x4 = 0"]},
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_panel_system_matches_plm_at_its_components(case):
    equations, options = CASES[case]
    ref = R["system"][case]
    known = {"sigma_e": ref["idios"]}
    if case != "fe":
        known["sigma_u"] = ref["id"]
    fit = sp.panel_system(equations, DATA, id="id", **known, **options)
    np.testing.assert_allclose(fit.params, ref["coef"], rtol=1e-8)
    ratio = np.asarray(ref["se"]) / fit.std_errors.to_numpy()
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-8)


def test_plm_counts_the_idiosyncratic_variance_twice():
    """plm's ``id`` is the covariance of the unit means of the residuals.

    Those residuals come from the single-equation Swamy-Arora fits; their
    means have covariance ``sigma_u + sigma_e / T``, so ``T`` times it is
    already the weight of the between part."""
    resid = []
    for y, x in SUR.values():
        fit = sp.panel(
            DATA, f"{y} ~ {' + '.join(x)}", entity="id", time="t", method="re"
        )
        s2e, s2u = (fit.model_info[k] ** 2 for k in ("sigma_e", "sigma_u"))
        assert s2e > 0 and s2u > 0
        resid.append(DATA[y] - fit.params["Intercept"] - DATA[x] @ fit.params[x])
    means = pd.concat(resid, axis=1).groupby(DATA["id"]).mean().to_numpy()
    np.testing.assert_allclose(means.T @ means / 39, R["system"]["re"]["id"], rtol=1e-6)
