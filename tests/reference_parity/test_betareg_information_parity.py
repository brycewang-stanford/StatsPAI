"""``sp.betareg(information=...)`` against R ``betareg``.

R ``betareg`` reports standard errors from the expected (Fisher)
information unless ``hessian = TRUE``; Stata ``betareg`` and StatsPAI's
default use the observed information. ``information='expected'``
computes the Fisher information in closed form (derived from the beta
log-likelihood in ``_beta_expected_information``).

Frozen reference: R 4.5.2, betareg 3.2.4,
``_fixtures/_generate_betareg_information_R.R`` ->
``_fixtures/betareg_information_R.json`` on
``_fixtures/betareg_information.csv`` (600 rows, seed 20261217, variable
dispersion). Four mean links, constant and modelled precision, log
precision link. Track A module 61_betareg's R default rows are checked
as well.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

from ._intervals import coefficients, every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(
    logit=None,
    probit=None,
    poisson=None,
    nbreg=None,
    glm=None,
    ologit=None,
    oprobit=None,
    mlogit=None,
    clogit=None,
    truncreg=None,
    betareg=None,
    biprobit=None,
    heckman=None,
    tobit=None,
    ppmlhdfe=None,
    qreg=coefficients,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = json.loads(
    (HERE / "_fixtures" / "betareg_information_R.json").read_text(encoding="utf-8")
)

CONFIGS = {
    "logit_z": ("logit", ["z1"]),
    "probit": ("probit", None),
    "cloglog_z": ("cloglog", ["z1"]),
    "loglog": ("loglog", None),
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(HERE / "_fixtures" / "betareg_information.csv")


@pytest.mark.parametrize("key", list(CONFIGS))
def test_expected_information_matches_r_default(data, key):
    """R's estimates stop at Fisher scoring's tolerance (1.6e-10 from
    ours at worst); the SEs are closed form at the estimate, 2e-11 apart.
    Both held to 1e-8 relative."""
    link, z = CONFIGS[key]
    fit = sp.betareg(
        data, y="y", x=["x1", "x2"], z=z, link=link, information="expected"
    )
    ref = R[f"{key}_expected"]
    np.testing.assert_allclose(fit.params.to_numpy(), ref["coef"], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["se"], rtol=1e-8)
    assert fit.model_info["information"] == "expected"


@pytest.mark.parametrize("key", list(CONFIGS))
def test_observed_information_matches_r_hessian(data, key):
    """``hessian = TRUE`` is optim's finite-difference Hessian, accurate
    to about 4e-7 here; StatsPAI's observed information is analytic.
    Held to 2e-6 relative for that reason."""
    link, z = CONFIGS[key]
    fit = sp.betareg(data, y="y", x=["x1", "x2"], z=z, link=link)
    ref = R[f"{key}_observed"]
    np.testing.assert_allclose(fit.std_errors.to_numpy(), ref["se"], rtol=2e-6)
    assert fit.model_info["information"] == "observed"


def test_track_a_61_betareg_r_default_rows():
    df = pd.read_csv(ROOT / "tests" / "r_parity" / "data" / "61_betareg.csv")
    rows = json.loads(
        (ROOT / "tests" / "r_parity" / "results" / "61_betareg_R.json").read_text(
            encoding="utf-8"
        )
    )["rows"]
    ref = {r["statistic"]: r for r in rows}
    fit = sp.betareg(df, y="y", x=["x1", "x2"], information="expected")
    labels = ["beta_intercept", "beta_x1", "beta_x2", "ln_phi"]
    for name, lab in zip(fit.params.index, labels):
        assert fit.params[name] == pytest.approx(ref[lab]["estimate"], rel=1e-9)
        assert fit.std_errors[name] == pytest.approx(ref[lab]["se"], rel=1e-9)


def test_point_estimates_do_not_depend_on_information(data):
    obs = sp.betareg(data, y="y", x=["x1", "x2"], z=["z1"])
    exp = sp.betareg(data, y="y", x=["x1", "x2"], z=["z1"], information="expected")
    np.testing.assert_allclose(obs.params.to_numpy(), exp.params.to_numpy(), rtol=1e-12)


def test_invalid_and_unsupported_combinations_are_refused(data):
    with pytest.raises(MethodIncompatibility, match="information="):
        sp.betareg(data, y="y", x=["x1"], information="fisher")
    with pytest.raises(MethodIncompatibility, match="robust"):
        sp.betareg(data, y="y", x=["x1"], robust="robust", information="expected")
