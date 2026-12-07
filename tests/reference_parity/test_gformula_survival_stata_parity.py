"""``sp.gformula_survival`` against Stata 18 on the bundled NHEFS data
(Hernán and Robins, *What If*, Programs 17.2-17.4).

Stata steps (the book's ``chapter17.do`` with ``predict double`` so the
hazards are not rounded to float, and ``nlcom`` for the standard errors):

    gen survtime = cond(death == 1, (yrdth - 83)*12 + modth, 120)
    gen time = 0
    expand survtime if time == 0
    bysort seqn: replace time = _n - 1
    gen event = (time == survtime - 1 & death == 1)
    logit event qsmk qsmk#c.time qsmk#c.time#c.time c.time c.time#c.time ///
        [$X] [pw=sw], vce(cluster seqn)
    * survival: expand 120, predict double p, pr, mean of exp(sum(ln(1-p)))
    * SE at t = 24: nlcom of exp(sum_k ln(invlogit(-xb_k))) over k = 0..23

The book prints ``.82010562`` / ``.76178629`` for 17.2 (float-stored
predictions); the double-precision values are below.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

HZ = "qsmk + qsmk:time + qsmk:I(time**2) + time + I(time**2)"
X = (
    "sex + race + age + I(age**2) + C(education) + smokeintensity"
    " + I(smokeintensity**2) + smokeyrs + I(smokeyrs**2) + C(exercise)"
    " + C(active) + wt71 + I(wt71**2)"
)


@pytest.fixture(scope="module")
def nhefs() -> pd.DataFrame:
    df = sp.datasets.nhefs()
    df["survtime"] = np.where(df.death == 1, (df.yrdth - 83) * 12 + df.modth, 120.0)
    return df


def _gf(df: pd.DataFrame, formula: str, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.gformula_survival(
            df, duration="survtime", event="death", treat="qsmk", formula=formula, **kw
        )


def test_program_17_2_curves_and_delta_se(nhefs):
    r = _gf(nhefs, HZ)
    assert r.n_person_time == 176764 and r.n_events == 318
    c = r.curves.set_index("time")
    # nlcom after logit ..., vce(cluster seqn); t = 24 (k = 0..23)
    assert c.loc[24, "S0"] == pytest.approx(9.73276968698477e-01, rel=1e-9)
    assert c.loc[24, "S1"] == pytest.approx(9.58275856149581e-01, rel=1e-9)
    assert c.loc[24, "diff"] == pytest.approx(-1.50011125488964e-02, rel=1e-7)
    # 1e-6: Stata's SEs come from nlcom's numerical derivatives
    assert c.loc[24, "se_S0"] == pytest.approx(3.68530940509681e-03, rel=1e-6)
    assert c.loc[24, "se_S1"] == pytest.approx(8.42024404461988e-03, rel=1e-6)
    assert c.loc[24, "se_diff"] == pytest.approx(9.19140986015668e-03, rel=1e-6)
    # predict double, t = 120: the book's printed (float) .82010562 / .76178629
    assert r.survival[0] == pytest.approx(0.82010561723710651, abs=1e-7)
    assert r.survival[1] == pytest.approx(0.76178628722042763, abs=1e-6)


def test_program_17_4_standardised(nhefs):
    r = _gf(nhefs, HZ + " + " + X)
    # logit ... $X, vce(cluster seqn); predict double; time == 119
    assert r.survival[0] == pytest.approx(8.05139752330482e-01, rel=1e-9)
    assert r.survival[1] == pytest.approx(8.07025587712895e-01, rel=1e-9)
    assert r.estimate == pytest.approx(1.88583538241316e-03, rel=1e-7)


def test_program_17_3_ip_weighted(nhefs):
    df = nhefs.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        den = np.asarray(sp.logit("qsmk ~ " + X, data=df).predict(df), float)
    num = df.qsmk.mean()
    df["sw"] = np.where(df.qsmk == 1, num / den, (1 - num) / (1 - den))
    r = _gf(df, HZ, weights="sw")
    # logit ... [pw=sw], vce(cluster seqn) with sw from logit + predict double
    assert r.survival[0] == pytest.approx(8.04651646047030e-01, rel=1e-9)
    assert r.survival[1] == pytest.approx(8.06667250517550e-01, rel=1e-9)
    c = r.curves.set_index("time")
    assert c.loc[24, "diff"] == pytest.approx(-4.65307915852642e-04, rel=1e-6)
    # weights held fixed, as Stata's [pw=]: nlcom SE 7.64524263498124e-03
    assert c.loc[24, "se_diff"] == pytest.approx(7.64524263498124e-03, rel=1e-6)
