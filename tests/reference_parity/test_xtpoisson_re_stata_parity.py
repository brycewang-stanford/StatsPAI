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
