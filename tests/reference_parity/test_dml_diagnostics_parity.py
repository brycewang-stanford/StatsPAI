"""Reference parity: sp.dml_diagnostics against R DoubleML residual summaries.

Fixture ``_fixtures/dml_diagnostics_R.json`` is written by
``_fixtures/_generate_dml_diagnostics_R.R`` (R 4.5.2, DoubleML 1.0.2, mlr3
1.6.0, e1071 1.7.17; versions inside the fixture) from
``_fixtures/ml_causal_panel.csv``, read here as the same bytes.

DoubleML fits the partially linear model with linear-regression learners on
the five folds stored in the CSV, so neither side draws a random number.
``sp.dml_diagnostics`` summarises the cross-fitted residuals of the fit:
R computes the same summaries from DoubleML's own residuals with
``quantile(type = 7)``, ``sd``, ``e1071::skewness`` / ``kurtosis`` (type 1,
the moment estimators) and ``cor``.

Compared: the estimate and standard error the report repeats, the overlap
table (quantiles of ``|D - m_hat|``), the standard deviation, skewness and
excess kurtosis of the centred outcome residual, and the correlation of each
covariate with the treatment and outcome residuals.

Tolerance: 1e-9 relative for the moments, quantiles and the estimate
(least squares on identical doubles, observed 1e-13). The balance
correlations are residual correlations of order 1e-3, i.e. differences of
nearly cancelling sums, so they are compared at 1e-12 absolute.

Not covered: the propensity-based overlap table of the IRM branch (it needs
a classifier, and the two packages' logistic learners differ in
regularisation), and the plots.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_REF = json.loads((_FIX / "dml_diagnostics_R.json").read_text(encoding="utf-8"))
_DF = pd.read_csv(_FIX / "ml_causal_panel.csv")

# closed-form summaries of least-squares residuals on identical doubles
REL = 1e-9


@pytest.fixture(scope="module")
def diag():
    fit = sp.dml(
        _DF,
        y="y",
        treat="d",
        covariates=["x1", "x2", "x3"],
        model="plr",
        ml_g="linear",
        ml_m="linear",
        fold_indices="fold",
    )
    return sp.dml_diagnostics(fit)


def test_fixture_versions():
    assert _REF["meta"]["DoubleML"] == "1.0.2"
    assert _REF["meta"]["n"] == len(_DF)
    assert _REF["meta"]["n_folds"] == _DF["fold"].nunique()


def test_dml_diagnostics_repeats_the_doubleml_estimate(diag):
    assert diag.method == "PLR"
    assert diag.n_obs == _REF["meta"]["n"]
    assert diag.estimate == pytest.approx(_REF["estimate"], rel=REL)
    assert diag.se == pytest.approx(_REF["se"], rel=REL)


def test_dml_diagnostics_overlap_table_matches_r_quantiles(diag):
    table = diag.overlap_table.set_index("quantile")["value"]
    assert list(table.index) == ["min", "p10", "median", "p90", "max"]
    for name, value in _REF["overlap"].items():
        assert table[name] == pytest.approx(value, rel=REL)
    assert diag.n_clipped_low == 0 and diag.n_clipped_high == 0


def test_dml_diagnostics_residual_moments_match_r(diag):
    ref = _REF["score"]
    assert diag.score_sd == pytest.approx(ref["sd"], rel=REL)
    assert diag.score_skew == pytest.approx(ref["skew"], rel=REL)
    assert diag.score_kurtosis == pytest.approx(ref["kurtosis"], rel=REL)
    # centred by construction
    assert abs(diag.score_mean) <= 1e-12 * diag.score_sd


def test_dml_diagnostics_balance_table_matches_r_correlations(diag):
    table = diag.balance_table.set_index("variable")
    assert list(table.index) == ["x1", "x2", "x3"]
    for name, ref in _REF["balance"].items():
        for col in ("corr_d_resid", "corr_y_resid"):
            assert table.loc[name, col] == pytest.approx(ref[col], abs=1e-12)
