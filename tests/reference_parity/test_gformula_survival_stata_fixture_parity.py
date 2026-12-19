"""``sp.gformula_survival`` against a frozen Stata 18 run on NHEFS.

Programs 17.2-17.4 of Hernan and Robins, *What If*: a pooled logistic
hazard model on person-months, survival as the running product of one
minus the predicted hazard, standardised over the covariates of all
persons (17.4) or IP weighted (17.3), and cluster-robust delta-method
standard errors (``nlcom``).

Reference: ``_fixtures/_generate_gformula_survival_Stata.do`` reads
``_fixtures/gformula_survival_data.csv`` (the bundled NHEFS columns) and
writes ``_fixtures/gformula_survival_Stata.json``.  Both sides maximise
the same likelihoods, so the tolerances below are the optimisers'
stopping precision: 1e-9 relative on survival probabilities, 1e-6 on
standard errors and on the IP-weighted quantities, whose weights come
from a second logit fit on each side.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "gformula_survival_Stata.json").read_text(encoding="utf-8"))

HZ = "qsmk + qsmk:time + qsmk:I(time**2) + time + I(time**2)"
X = (
    "sex + race + age + I(age**2) + C(education) + smokeintensity"
    " + I(smokeintensity**2) + smokeyrs + I(smokeyrs**2) + C(exercise)"
    " + C(active) + wt71 + I(wt71**2)"
)


@pytest.fixture(scope="module")
def nhefs() -> pd.DataFrame:
    df = pd.read_csv(FIX / "gformula_survival_data.csv")
    df["survtime"] = np.where(df.death == 1, (df.yrdth - 83) * 12 + df.modth, 120.0)
    return df


def _gf(df: pd.DataFrame, formula: str, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.gformula_survival(
            df, duration="survtime", event="death", treat="qsmk", formula=formula, **kw
        )


def test_program_17_2_curves_and_delta_se(nhefs):
    ref = REF["p17_2"]
    r = _gf(nhefs, HZ)
    assert r.n_person_time == REF["meta"]["n_person_time"]
    assert r.n_events == REF["meta"]["n_events"]
    c = r.curves.set_index("time")
    assert c.loc[24, "S0"] == pytest.approx(ref["S0_24"], rel=1e-9)
    assert c.loc[24, "S1"] == pytest.approx(ref["S1_24"], rel=1e-9)
    assert r.survival[0] == pytest.approx(ref["S0_120"], rel=1e-9)
    assert r.survival[1] == pytest.approx(ref["S1_120"], rel=1e-9)
    # a difference of two numbers near one: 1e-9 on each is 1e-7 on it
    assert c.loc[24, "diff"] == pytest.approx(ref["diff_24"], rel=1e-7)
    assert c.loc[24, "se_S0"] == pytest.approx(ref["se_S0_24"], rel=1e-6)
    assert c.loc[24, "se_S1"] == pytest.approx(ref["se_S1_24"], rel=1e-6)
    assert c.loc[24, "se_diff"] == pytest.approx(ref["se_diff_24"], rel=1e-6)


def test_program_17_4_standardised(nhefs):
    ref = REF["p17_4"]
    r = _gf(nhefs, HZ + " + " + X)
    assert r.survival[0] == pytest.approx(ref["S0_120"], rel=1e-9)
    assert r.survival[1] == pytest.approx(ref["S1_120"], rel=1e-9)
    assert r.estimate == pytest.approx(ref["diff_120"], rel=1e-6)


def test_program_17_3_ip_weighted(nhefs):
    ref = REF["p17_3"]
    df = nhefs.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        den = np.asarray(sp.logit("qsmk ~ " + X, data=df).predict(df), float)
    num = df.qsmk.mean()
    df["sw"] = np.where(df.qsmk == 1, num / den, (1 - num) / (1 - den))
    r = _gf(df, HZ, weights="sw")
    c = r.curves.set_index("time")
    assert r.survival[0] == pytest.approx(ref["S0_120"], rel=1e-6)
    assert r.survival[1] == pytest.approx(ref["S1_120"], rel=1e-6)
    assert c.loc[24, "S0"] == pytest.approx(ref["S0_24"], rel=1e-6)
    assert c.loc[24, "S1"] == pytest.approx(ref["S1_24"], rel=1e-6)
    assert c.loc[24, "se_diff"] == pytest.approx(ref["se_diff_24"], rel=1e-6)
