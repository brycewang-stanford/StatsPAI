"""sp.diagnose against R (``lmtest``, ``car``) and Stata (``estat``), on
frozen fixtures.

``sp.diagnose`` runs three tests on one least-squares fit. Each is compared
with the command that defines it, on the estimation sample the references
use (complete cases of the outcome and the regressors):

* heteroskedasticity: ``lmtest::bptest(fit)`` (studentized, all
  regressors) and Stata ``estat hettest, rhs iid``;
* functional form: ``lmtest::resettest(fit)`` (powers 2 and 3 of the fitted
  values). Stata's ``estat ovtest`` uses powers 2 to 4, which
  ``sp.diagnose`` does not compute, so there is no Stata row;
* variance inflation: ``car::vif(fit)`` and Stata ``estat vif``.

References. ``_fixtures/_generate_diagnose_R.R`` (R 4.5.2, lmtest 0.9-40,
car 3.1-5) wrote ``_fixtures/diagnose_R.json`` at 17 significant digits;
``_fixtures/_generate_diagnose_Stata.do`` (Stata 18 MP) wrote
``_fixtures/diagnose_Stata.csv``. Neither runs at test time.

Data. ``_fixtures/diagnose.csv`` (250 rows, six empty cells), written by
``_fixtures/_generate_diagnose_data.py``.

Tolerance. All three are closed forms of least-squares fits: 1e-9 relative
against R. Stata's exported p-values keep 12 significant digits
(``%24.17g`` of a number below 1e-4), so they are held to 1e-10. The
variance inflation of x1 and x2 in the three-regressor model is about 8,
which costs under one digit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
TOL = 1e-9  # closed forms of least-squares fits
MODELS = {"x123": ["x1", "x2", "x3"], "x13": ["x1", "x3"], "x32": ["x3", "x2"]}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "diagnose.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def r_ref():
    return json.loads((FIX / "diagnose_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def stata_ref():
    tab = pd.read_csv(FIX / "diagnose_Stata.csv", float_precision="round_trip")
    return dict(zip(tab["key"], tab["value"]))


def test_fixture_versions(r_ref, stata_ref):
    assert r_ref["versions"]["lmtest"] == "0.9.40"
    assert r_ref["versions"]["car"] == "3.1.5"
    assert stata_ref["version_stata"] == 18


@pytest.mark.parametrize("key", list(MODELS))
def test_diagnose_matches_lmtest_and_car(data, r_ref, key):
    r = r_ref[key]
    out = sp.diagnose(data, "y", MODELS[key], print_results=False)
    het = out["het_test"]
    assert het["statistic"] == pytest.approx(r["bp"]["statistic"], rel=TOL)
    assert het["pvalue"] == pytest.approx(r["bp"]["pvalue"], rel=TOL)
    assert het["df"] == r["bp"]["df"]
    reset = out["reset_test"]
    assert reset["statistic"] == pytest.approx(r["reset"]["statistic"], rel=TOL)
    assert reset["pvalue"] == pytest.approx(r["reset"]["pvalue"], rel=TOL)
    assert (reset["df1"], reset["df2"]) == (r["reset"]["df1"], r["reset"]["df2"])
    # the residual degrees of freedom pin the estimation sample
    assert reset["df2"] == r["nobs"] - len(MODELS[key]) - 1 - 2
    vif = out["vif"].set_index("variable")
    for name in MODELS[key]:
        assert vif.loc[name, "VIF"] == pytest.approx(r["vif"][name], rel=TOL)
        assert vif.loc[name, "1/VIF"] == pytest.approx(1 / r["vif"][name], rel=TOL)


@pytest.mark.parametrize("key", list(MODELS))
def test_diagnose_matches_stata_estat(data, stata_ref, key):
    out = sp.diagnose(data, "y", MODELS[key], print_results=False)
    het = out["het_test"]
    assert het["statistic"] == pytest.approx(stata_ref[f"{key}_bp_statistic"], rel=TOL)
    # 12 significant digits in the exported p-value
    assert het["pvalue"] == pytest.approx(stata_ref[f"{key}_bp_pvalue"], rel=1e-10)
    assert het["df"] == stata_ref[f"{key}_bp_df"]
    vif = out["vif"].set_index("variable")
    for name in MODELS[key]:
        assert vif.loc[name, "VIF"] == pytest.approx(
            stata_ref[f"{key}_vif_{name}"], rel=TOL
        )
