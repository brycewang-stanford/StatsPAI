"""``sp.frontdoor`` (continuous treatment) against Stata ``sem`` / ``regress``.

With a continuous treatment ``sp.frontdoor`` / ``sp.front_door`` report the
slope of ``E[Y | do(D = d)]`` under linear models: the coefficient of D in
``M ~ D (+ X)`` times the coefficient of M in ``Y ~ M + D (+ X)``. That is
the indirect effect of D on Y in the linear structural model, which Stata
reports after ``sem (m <- d) (y <- m d)`` as ``estat teffects``, and the
product of two ``regress`` coefficients.

Same bytes on both sides: ``_fixtures/frontdoor_data.csv`` (800 units, an
unobserved common cause of D and Y; ``_generate_frontdoor_data.py``).
Stata 18 wrote ``frontdoor_Stata.json`` (``_generate_frontdoor_Stata.do``),
without and with a covariate in both equations.

Tolerance 1e-10 against ``regress`` (two least-squares fits; observed
4e-16) and against ``sem``'s indirect effect (maximum likelihood of a
just-identified recursive model, the same point estimate; observed 1e-15).

Not compared: the standard error (StatsPAI bootstraps it, ``sem`` uses the
delta method on the information matrix), and the binary-treatment branch,
a plug-in of Pearl's front-door formula for which no R or Stata estimator
of the same kind was found (``frontdoor`` is not on SSC; ``flexCausal``,
the R package found for front-door models on r-universe, offers one-step
and TMLE estimators). Its evidence is the known-truth test in
``test_frontdoor_parity.py``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "frontdoor_Stata.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "frontdoor_data.csv")


def _fit(covariates):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.frontdoor(DATA, "y", "d", "m", X=covariates, n_boot=20, seed=0)


@pytest.mark.parametrize("key,covariates", [("plain", None), ("covariate", ["x1"])])
def test_linear_front_door_equals_sem_indirect_effect(key, covariates):
    ref = REF[key]
    res = _fit(covariates)
    assert res.model_info["treatment_type"] == "continuous"
    assert res.estimate == pytest.approx(ref["sem_indirect"], rel=1e-10)
    assert res.estimate == pytest.approx(ref["b_m_on_d"] * ref["t_y_on_m"], rel=1e-10)


def test_alias_and_backend_return_the_same_estimate():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = sp.front_door(
            DATA, y="y", treat="d", mediator="m", covariates=["x1"], n_boot=20, seed=0
        )
    assert _fit(["x1"]).estimate == back.estimate
    assert len(DATA) == REF["meta"]["n"]
