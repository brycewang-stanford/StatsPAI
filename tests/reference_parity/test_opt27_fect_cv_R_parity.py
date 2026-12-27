"""The cross-validation options of ``sp.fect`` against R ``fect`` 2.4.1.

``cv_method``, ``cv_prop``, ``cv_nobs``, ``cv_buffer``, ``cv_donut``,
``criterion`` and ``cv_rule`` away from their defaults: the score of every
candidate, the candidate picked and the effect after the refit. The holdout
cells are random in both programs. In the "replay" runs fect's own draws are
fed to our fold loop, rejected draws included; in the "fixed" runs
(``cv_prop=1``, one possible anchor per unit) no randomness is left and the
two programs build the same folds by themselves.

Generator: ``_fixtures/_generate_opt27_fect_cv.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.synth import _fect_cv

pytestmark = pytest.mark.filterwarnings("ignore")

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "opt27_fect_cv_R.json").read_text(encoding="utf-8"))
SCORES = ("MSPE", "GMSPE", "Moment")
# both sides stop the EM iterations of the folds at fect's own 1e-3, at the
# same iterate; what is left is rounding times the number of iterations
RTOL = 1e-6

REPLAY = {
    "ife_treated_gmspe_1pct": dict(
        method="ife", cv_method="treated_units", criterion="gmspe", cv_rule="1pct"
    ),
    "mc_treated_gmspe_1pct": dict(
        method="mc", cv_method="treated_units", criterion="gmspe", cv_rule="1pct"
    ),
    "ife_block_moment": dict(
        method="ife",
        cv_method="block",
        cv_prop=0.2,
        cv_nobs=4,
        cv_donut=1,
        criterion="moment",
        cv_rule="min",
    ),
    "ife_rolling_prop_buffer": dict(
        method="ife", cv_prop=0.5, cv_nobs=2, cv_buffer=3, cv_rule="min"
    ),
    "mc_rolling_nobuffer": dict(
        method="mc",
        cv_prop=0.4,
        cv_nobs=4,
        cv_buffer=0,
        criterion="gmspe",
        cv_rule="1pct",
    ),
}
FIXED = {
    "buffer1": dict(method="ife", min_t0=17, cv_nobs=3, cv_buffer=1, cv_rule="1pct"),
    "buffer5": dict(
        method="ife",
        min_t0=17,
        cv_nobs=3,
        cv_buffer=5,
        criterion="gmspe",
        cv_rule="min",
    ),
    "nobs5": dict(method="mc", min_t0=15, cv_nobs=5, cv_buffer=2, cv_rule="1pct"),
}


def _check(fit, ref):
    cv = fit.model_info["cv"]
    table = cv["table"]
    for name in SCORES:
        # fect fills the candidates after an early stop with 1e20
        target = np.array(ref[name], dtype=float)
        assert (target[len(table) :] == 1e20).all()
        np.testing.assert_allclose(table[name], target[: len(table)], rtol=RTOL)
    np.testing.assert_allclose(cv["selected"], ref["selected"], rtol=RTOL)
    np.testing.assert_allclose(fit.estimate, ref["att"], rtol=RTOL)


@pytest.mark.parametrize("case", REPLAY)
def test_scores_and_selection_on_the_draws_of_fect(case, monkeypatch):
    ref, options = REF["replay"][case], REPLAY[case]
    draws = [
        (np.asarray(d["cv"], dtype=int) - 1, np.asarray(d["est"], dtype=int) - 1)
        for d in ref["draws"]
    ]
    left = iter(draws)
    if options.get("cv_method", "rolling") == "rolling":
        monkeypatch.setattr(_fect_cv, "_rolling_folds", lambda *a, **k: list(left))
    else:
        monkeypatch.setattr(_fect_cv, "_cv_sample", lambda *a, **k: next(left))
    fit = sp.fect(
        pd.read_csv(FIX / "fect_stata.csv"),
        "y",
        "d",
        "id",
        "t",
        covariates=["x1", "x2"],
        cv=True,
        k=4,
        r_range=(0, 4),
        max_iter=5000,
        **options,
    )
    # every draw was used: the same ones were rejected and accepted
    assert next(left, None) is None
    _check(fit, ref)


@pytest.mark.parametrize("case", FIXED)
def test_the_whole_selection_without_random_folds(case):
    d = pd.read_csv(FIX / "fect_cv_data.csv")
    d = d[d.time <= 20]
    onset = d.time.where(d.D == 1, np.inf).groupby(d.id).transform("min")
    # units that lack an early period are not eligible for the holdout
    d = d[(onset >= 18) & ~((d.id % 2 == 0) & (d.time == 1 + d.id % 3))]
    fit = sp.fect(
        d,
        "Y",
        "D",
        "id",
        "time",
        covariates=["X1", "X2"],
        cv=True,
        k=2,
        r_range=(0, 4),
        cv_prop=1.0,
        max_iter=5000,
        **FIXED[case],
    )
    _check(fit, REF["fixed"][case])
