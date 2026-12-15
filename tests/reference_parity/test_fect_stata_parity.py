"""``sp.fect(parity="stata")`` vs the Stata command ``fect``.

``fect_stata.csv`` is an unbalanced simulated panel with two weak factors;
``fect_stata_Stata.csv`` holds the ATT of Stata's command for three models,
with and without covariates, at four tolerances, and its cross-validation
scores for 0 to 4 factors. Generators sit beside the files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_REF = pd.read_csv(_FIX / "fect_stata_Stata.csv")
_FITS = _REF[_REF.model != "cv"]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_csv(_FIX / "fect_stata.csv")


def _fit(panel, row, **kw):
    model = {"fe": {}, "ife": {"r": int(row.value)}, "mc": {"lam": row.value}}
    return sp.fect(
        panel,
        "y",
        "d",
        "id",
        "t",
        covariates=["x1", "x2"] if row.covariates else None,
        method=row.model,
        **model[row.model],
        **kw,
    )


@pytest.mark.parametrize("i", _FITS.index)
def test_att_matches_stata_at_every_tolerance(panel, i) -> None:
    """Stata iterates in single precision: agreement to 2e-7 absolute on
    effects of order one, at tolerances where the estimate is still moving
    by up to 0.5."""
    row = _FITS.loc[i]
    got = _fit(panel, row, tol=float(row.tol), max_iter=50000, parity="stata")
    assert got.estimate == pytest.approx(row.att, abs=2e-7)
    assert got.model_info["parity"] == "stata"


def test_loose_tolerance_separates_the_two_rules_and_a_tight_one_does_not(
    panel,
) -> None:
    row = _FITS[(_FITS.model == "ife") & (_FITS.value == 2)].iloc[0]
    loose = [_fit(panel, row, tol=1e-2, parity=p).estimate for p in (None, "stata")]
    tight = [
        _fit(panel, row, tol=1e-9, max_iter=50000, parity=p).estimate
        for p in (None, "stata")
    ]
    assert abs(loose[0] - loose[1]) > 0.01
    assert tight[0] == pytest.approx(tight[1], abs=1e-5)


def test_stata_cv_scores_lie_in_the_spread_of_ours(panel) -> None:
    """Stochastic screen: Stata draws its folds from a fixed internal seed.
    Its scores for 0 to 3 factors lie inside the range of 6 of our fold draws widened by
    20 %, and both pick the same number of factors."""
    ref = _REF[_REF.model == "cv"].att.to_numpy()[:4]
    scores, picks = [], []
    for seed in range(6):
        info = sp.fect(
            panel,
            "y",
            "d",
            "id",
            "t",
            method="ife",
            cv=True,
            r_range=(0, 3),
            cv_method="block",
            k=10,
            cv_nobs=3,
            cv_donut=0,
            cv_rule="min",
            tol=1e-4,
            max_iter=2000,
            seed=seed,
            parity="stata",
        ).model_info["cv"]
        scores.append(info["table"]["MSPE"].to_numpy())
        picks.append(info["selected"])
    lo, hi = np.min(scores, axis=0), np.max(scores, axis=0)
    assert ((ref > lo / 1.2) & (ref < hi * 1.2)).all()
    assert float(np.argmin(ref)) == float(pd.Series(picks).mode()[0])


def test_parity_value_is_checked(panel) -> None:
    with pytest.raises(sp.MethodIncompatibility, match="parity must be"):
        sp.fect(panel, "y", "d", "id", "t", parity="r")
