"""``sp.probit`` / ``sp.cloglog(information='expected')`` against R ``glm``.

R's ``glm`` inverts the expected (Fisher scoring) information for every
link; Stata's ``probit`` / ``cloglog`` and StatsPAI's default invert the
observed one. The two differ for a non-canonical link (Track A module
``48_probit``: 0.3% on the intercept SE). ``information='expected'``
reproduces R.

References: ``_fixtures/_generate_binary_information_R.R`` (R ``glm`` with
``epsilon = 1e-14``, ``sandwich::vcovHC``) on the synthetic
``_fixtures/binary_information.csv``; and the committed Track A golden
``tests/r_parity/results/48_probit_R.json`` (R ``glm`` at its default
``epsilon = 1e-8``, whose stopping point bounds that comparison at ~1e-8).
R is not executed in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent
FIX = HERE / "_fixtures"
ROOT = HERE.parent


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "binary_information_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "binary_information.csv")


def _fit(link, df, **kw):
    fn = {"probit": sp.probit, "cloglog": sp.cloglog}[link]
    return fn(formula="y ~ x1 + x2", data=df, tol=1e-12, **kw)


@pytest.mark.parametrize("link", ["probit", "cloglog"])
@pytest.mark.parametrize(
    "robust, key", [("nonrobust", "se"), ("hc0", "se_hc0"), ("hc1", "se_hc1")]
)
def test_expected_information_reproduces_r_glm(data, ref, link, robust, key):
    res = _fit(link, data, information="expected", robust=robust)
    r = ref[link]
    # 1e-7: glm's IRLS stops on the deviance change and leaves a score of
    # 9e-8 (probit) / 5e-7 (cloglog) even at epsilon = 1e-14; StatsPAI's
    # Newton steps end at 1e-14, so the gap is R's stopping point.
    np.testing.assert_allclose(res.params.to_numpy(), r["coef"], rtol=1e-7)
    np.testing.assert_allclose(res.std_errors.to_numpy(), r[key], rtol=1e-7)
    assert res.model_info["information"] == "expected"


@pytest.mark.parametrize("link", ["probit", "cloglog"])
def test_observed_information_stays_the_default(data, ref, link):
    """The default is unchanged (Stata's observed information), and on a
    non-canonical link it is not R's number."""
    default = _fit(link, data)
    assert default.model_info["information"] == "observed"
    gap = np.abs(default.std_errors.to_numpy() / np.asarray(ref[link]["se"]) - 1)
    assert gap.max() > 1e-4


def test_logit_information_is_one_matrix(data):
    """Identity: for the canonical logit link the observed and expected
    information coincide, so glm's expected SE equals the default."""
    obs = sp.glm("y ~ x1 + x2", data=data, family="binomial")
    exp_ = sp.glm("y ~ x1 + x2", data=data, family="binomial", information="expected")
    np.testing.assert_allclose(obs.std_errors, exp_.std_errors, rtol=1e-10)


def test_probit_track_a_golden():
    """Track A module 48's R rows are glm's default SEs."""
    df = pd.read_csv(ROOT / "r_parity" / "data" / "48_probit.csv")
    rows = json.loads(
        (ROOT / "r_parity" / "results" / "48_probit_R.json").read_text(encoding="utf-8")
    )["rows"]
    r = {row["statistic"]: row["se"] for row in rows}
    res = sp.probit(formula="y ~ x1 + x2", data=df, information="expected")
    got = dict(zip(["intercept", "x1", "x2"], res.std_errors.to_numpy()))
    for name, se in got.items():
        assert abs(se / r[f"beta_{name}"] - 1) < 1e-7


def test_information_value_is_checked(data):
    with pytest.raises(sp.MethodIncompatibility, match="information"):
        sp.probit(formula="y ~ x1", data=data, information="fisher")
