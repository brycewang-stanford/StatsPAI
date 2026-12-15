"""``sp.xtpoisson`` (gamma random effects) against Stata 18 ``xtpoisson, re``.

Data: ``tests/fixtures/book_dec05r2_multilevel/xtp.csv`` (40 panels x 3),
read by Stata with ``import delimited ..., asdouble``; ``xtset id``.
Commands:

    xtpoisson y x, re
    xtpoisson y x, re exposure(e)

The panel likelihood is closed form, so the tolerance is the optimisers'
gradient criterion: 1e-7 relative on the estimates and standard errors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "book_dec05r2_multilevel"


def _data() -> pd.DataFrame:
    return pd.read_csv(FIX / "xtp.csv")


def test_xtpoisson_re_matches_stata() -> None:
    fit = sp.xtpoisson(_data(), "y", ["x"], "id")
    # e(b): x, _cons, /lnalpha
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.425557315501713, 0.578767121616708, -0.48359311915804],
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [0.0818330535088173, 0.143012163863806, 0.296066980602103],
        rtol=1e-7,
    )
    assert fit.model_info["ll"] == pytest.approx(-203.9504264242826, rel=1e-11)
    assert fit.model_info["re_alpha"] == pytest.approx(0.616564018969662, rel=1e-7)
    assert fit.diagnostics["lr_test_alpha"]["chi2"] == pytest.approx(
        71.140715403752, rel=1e-7
    )


def test_xtpoisson_re_exposure_matches_stata() -> None:
    fit = sp.xtpoisson(_data(), "y", ["x"], "id", exposure="e")
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.533848068016422, 0.321940912593721, -0.593022207093648],
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [0.0830667632768671, 0.138079561072717, 0.309250179666904],
        rtol=1e-7,
    )
    assert fit.model_info["ll"] == pytest.approx(-193.9310384252278, rel=1e-11)


def test_xtpoisson_irr_is_exp_of_coefficients() -> None:
    # Identity: irr=True reports exp(b) with delta-method SEs exp(b) * se(b).
    base = sp.xtpoisson(_data(), "y", ["x"], "id")
    irr = sp.xtpoisson(_data(), "y", ["x"], "id", irr=True)
    b, s = base.params.to_numpy(), base.std_errors.to_numpy()
    np.testing.assert_allclose(irr.params.to_numpy()[:2], np.exp(b[:2]), rtol=1e-8)
    np.testing.assert_allclose(
        irr.std_errors.to_numpy()[:2], np.exp(b[:2]) * s[:2], rtol=1e-6
    )


def test_xtpoisson_irr_table_matches_stata() -> None:
    """``xtpoisson y x, re irr``, ``r(table)``: the test and the interval are
    those of the coefficient. They were of IRR = 0, with a symmetric interval."""
    fit = sp.xtpoisson(_data(), "y", ["x"], "id", irr=True)
    z = [5.20031084329342, 4.04697828478339]
    p = [1.98955507183607e-07, 0.0000518830523458264]
    lower = [1.30364928991514, 1.34779298817301, -1.06387373814968]
    upper = [1.79669192235599, 2.36095408852901, 0.0966874998335999]
    np.testing.assert_allclose(fit.tvalues.to_numpy()[:2], z, rtol=1e-6)
    np.testing.assert_allclose(fit.pvalues.to_numpy()[:2], p, rtol=1e-6)
    ci = fit.conf_int().to_numpy()
    np.testing.assert_allclose(ci[:, 0], lower, rtol=1e-6)
    np.testing.assert_allclose(ci[:, 1], upper, rtol=1e-6)


def test_wald_tests_after_xtpoisson_irr_use_the_coefficients() -> None:
    plain = sp.xtpoisson(_data(), "y", ["x"], "id")
    ratio = sp.xtpoisson(_data(), "y", ["x"], "id", irr=True)
    for term in ("x = 0", "lnalpha = 0"):
        a, b = sp.test(plain, term), sp.test(ratio, term)
        assert b["statistic"] == pytest.approx(a["statistic"], rel=1e-8)
