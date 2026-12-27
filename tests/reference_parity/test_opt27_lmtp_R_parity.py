"""Options of ``sp.lmtp`` against R ``lmtp`` 1.5.4 (AGPL, black box).

``_fixtures/_generate_opt27_lmtp.R``, on the files of ``test_lmtp_parity.py``:
``trim``, ``bounds`` and cross-fitting on lmtp's own folds. ``.bound`` of lmtp
1.5.4 changes nothing whatever its value, against its help page; a bound that
binds is composed from ``glm``, which equals lmtp where it does not bind.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn.model_selection

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_lmtp_R.json").read_text(encoding="utf-8"))
LONG = dict(treatments=["A1", "A2"], covariates_time=[[], ["L2"]])
DESIGN = {
    "point": dict(treatments=["A"]),
    "long": LONG,
    "cens": dict(censoring=["C1", "C2"], **LONG),
}
# lmtp leaves its glm fits at R's default tolerance (test_lmtp_parity.py)
TOL = 3e-7


def _fit(design, y, **options):
    data = pd.read_csv(FX / f"lmtp_{design}.csv")
    return sp.lmtp(data, y, shift=0.5, baseline=["W"], **DESIGN[design], **options)


def _check(fit, ref, rtol=TOL):
    np.testing.assert_allclose(
        [fit.estimate, fit.se], [ref["est"], ref["se"]], rtol=rtol
    )


@pytest.mark.parametrize("estimator", ["tmle", "sdr"])
@pytest.mark.parametrize("design", list(DESIGN))
@pytest.mark.parametrize("y", ["Y", "Yb"])
def test_trim_and_folds(estimator, design, y, monkeypatch):
    key = f"{estimator}_{design}_{y}"
    _check(_fit(design, y, estimator=estimator, trim=0.9), R[f"trim_{key}"])

    ref = R[f"folds_{key}"]
    fold = np.array(ref["fold"])

    class Folds:
        def __init__(self, n_splits, **_):
            assert n_splits == 3

        def split(self, X):
            return [
                (np.flatnonzero(fold != v), np.flatnonzero(fold == v))
                for v in (1, 2, 3)
            ]

    monkeypatch.setattr(sklearn.model_selection, "KFold", Folds)
    _check(_fit(design, y, estimator=estimator, folds=3, trim=0.95), ref)


@pytest.mark.parametrize("estimator", ["tmle", "sdr"])
@pytest.mark.parametrize("design", list(DESIGN))
def test_bounds(estimator, design):
    fit = _fit(design, "Y", estimator=estimator, bounds=(-20, 25))
    _check(fit, R[f"bounds_{estimator}_{design}_Y"])


def test_bounds_must_contain_the_outcome():
    """lmtp stops; clipping the outcome would estimate the mean of another one."""
    assert R["narrow"]
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="exclude") as e:
        _fit("point", "Y", bounds=(-1, 3))
    assert "widen" in e.value.recovery_hint


@pytest.mark.parametrize("y", ["Y", "Yb"])
def test_bound(y):
    assert len(set(R["bound_ignored"])) == 1
    fit = _fit("long", y, bound=0.3)
    _check(fit, R[f"bound_{y}"], 1e-8)
    assert abs(fit.estimate / _fit("long", y).estimate - 1) > 1e-4
