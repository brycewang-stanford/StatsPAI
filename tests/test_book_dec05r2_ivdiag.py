"""ivreg2-family specification tests after 2SLS (report
baum-modern-econometrics-stata, item C3): sp.c_statistic (orthog()),
sp.iv_redundancy (redundant()), sp.pagan_hall (ivhettest) and
sp.cumby_huizinga (actest / ivactest).

Reference numbers are from Stata 18 MP with ivreg2 4.1.12, ranktest,
ivhettest 1.2.1, actest 2.0.16 and ivactest 1.0.6, run on the bytes of the
CSV that ``_data()`` writes (``import delimited ..., asdouble``; ``tsset t``).
Every statistic agrees to <= 1.4e-13 relative; the tests use 1e-9.
"""

import io
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

F1 = "y ~ x1 + x2 + (d1 ~ z1 + z2 + z3 + z4)"
F2 = "y ~ x1 + x2 + (d1 + d2 ~ z1 + z2 + z3 + z4)"
TOL = 1e-9


def _data() -> pd.DataFrame:
    """AR(1), heteroskedastic errors; z4 enters y directly (invalid)."""
    rng = np.random.default_rng(20261205)
    n = 200
    z = rng.normal(size=(n, 4))
    x1 = rng.normal(size=n)
    x2 = rng.uniform(size=n)
    e = np.zeros(n)
    eps = rng.normal(size=n) * (0.5 + np.abs(z[:, 0]))
    for t in range(n):
        e[t] = (0.4 * e[t - 1] if t else 0) + eps[t]
    v = 0.5 * e + rng.normal(size=n)
    w = rng.normal(size=n)
    d1 = 0.8 * z[:, 0] + 0.5 * z[:, 1] + 0.3 * z[:, 2] + 0.2 * z[:, 3] + 0.3 * x1 + v
    d2 = 0.3 * z[:, 0] - 0.6 * z[:, 1] + 0.5 * z[:, 3] + 0.4 * z[:, 2] + w + 0.3 * e
    y = 1 + 1.5 * d1 - 0.7 * d2 + 0.5 * x1 - 0.3 * x2 + e + 0.3 * z[:, 3]
    df = pd.DataFrame(
        dict(
            t=np.arange(1, n + 1),
            y=y,
            d1=d1,
            d2=d2,
            x1=x1,
            x2=x2,
            z1=z[:, 0],
            z2=z[:, 1],
            z3=z[:, 2],
            z4=z[:, 3],
            g=np.repeat(np.arange(40), 5),
        )
    ).round(8)
    # the CSV bytes Stata read, parsed exactly
    text = df.to_csv(index=False)
    return pd.read_csv(io.StringIO(text))


@pytest.fixture(scope="module")
def df():
    return _data()


def _fit(formula, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.ivreg(formula, data=data, **kw)


def _close(got, want):
    assert got == pytest.approx(want, rel=TOL, abs=0)


# ----------------------------------------------------------------------
#  C statistic
# ----------------------------------------------------------------------


def test_c_statistic_matches_ivreg2_orthog(df):
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), orthog(z4)  -> e(sargan), e(cstat)
    out = sp.c_statistic(_fit(F1, df), "z4")
    _close(out["j_full"], 12.5171092703505)
    _close(out["statistic"], 0.203666584479681)
    _close(out["pvalue"], 0.651777421118964)
    assert out["df"] == 1 and out["j_reduced_df"] == 2
    # ... , orthog(z4) robust  (equal after gmm2s robust)
    out = sp.c_statistic(_fit(F1, df, robust="hc1"), "z4")
    _close(out["j_full"], 12.9449325984689)
    _close(out["statistic"], 0.838203297087217)
    _close(out["pvalue"], 0.359911134807864)
    # ... , orthog(z4 z3) cluster(g)
    out = sp.c_statistic(_fit(F1, df, cluster="g"), ["z4", "z3"], data=df)
    _close(out["j_full"], 11.0301794443911)
    _close(out["statistic"], 3.83923645353877)
    _close(out["pvalue"], 0.146662943429315)
    # ... , orthog(x1): an included exogenous regressor, treated as endogenous
    _close(sp.c_statistic(_fit(F1, df), "x1")["statistic"], 0.0898930676051286)


def test_c_statistic_two_endog_and_absorb(df):
    # ivreg2 y x1 x2 (d1 d2 = z1 z2 z3 z4), orthog(z4 x1) [robust]:
    # the reduced equation is exactly identified, so C = J of the full one
    for kw, want in (({}, 2.18287592548532), ({"robust": "hc1"}, 2.04523228642012)):
        out = sp.c_statistic(_fit(F2, df, **kw), ["z4", "x1"])
        _close(out["statistic"], want)
        assert out["j_reduced"] == pytest.approx(0.0, abs=1e-10)
    # ivreg2 y x1 i.g (d1 = z1 z2 z3 z4), orthog(z4) robust
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = sp.iv(
            "y ~ x1 + (d1 ~ z1 + z2 + z3 + z4)", data=df, absorb="g", robust="hc1"
        )
    _close(sp.c_statistic(fe, "z4")["statistic"], 0.552932895262369)


def test_c_statistic_refusals(df):
    fit = _fit(F1, df)
    with pytest.raises(MethodIncompatibility, match="not instruments"):
        sp.c_statistic(fit, "d1")  # endogenous, not an instrument
    with pytest.raises(MethodIncompatibility, match="not instruments"):
        sp.c_statistic(fit, "Intercept")
    with pytest.raises(IdentificationFailure, match="not identified"):
        sp.c_statistic(_fit(F2, df), ["z1", "z2", "z3"])
    exact = _fit("y ~ x1 + x2 + (d1 ~ z1)", df)
    with pytest.raises(IdentificationFailure):
        sp.c_statistic(exact, "z1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        liml = sp.iv(F1, data=df, method="liml")
    with pytest.raises(MethodIncompatibility, match="kappa"):
        sp.c_statistic(liml, "z4")


# ----------------------------------------------------------------------
#  Redundancy
# ----------------------------------------------------------------------


def test_redundancy_matches_ivreg2_redundant(df):
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), redundant(z3) [robust | cluster(g)]
    out = sp.iv_redundancy(_fit(F1, df), "z3")
    _close(out["statistic"], 8.714472565501072)
    _close(out["pvalue"], 0.0031569373946775)
    _close(
        sp.iv_redundancy(_fit(F1, df, robust="hc1"), "z3")["statistic"],
        7.97496443526822,
    )
    _close(
        sp.iv_redundancy(_fit(F1, df, cluster="g"), "z3", data=df)["statistic"],
        8.01561921627881,
    )
    # ivreg2 y x1 x2 (d1 d2 = z1 z2 z3 z4), redundant(z2 z3) [robust | cluster(g)]
    for kw, want in (
        ({}, 97.8293805164092),
        ({"robust": "hc1"}, 53.0433805320817),
        ({"cluster": "g"}, 29.1159368765321),
    ):
        out = sp.iv_redundancy(_fit(F2, df, **kw), ["z2", "z3"], data=df)
        _close(out["statistic"], want)
        assert out["df"] == 4  # endogenous x tested


def test_redundancy_refusals(df):
    fit = _fit(F1, df)
    with pytest.raises(MethodIncompatibility, match="not excluded"):
        sp.iv_redundancy(fit, "x1")
    with pytest.raises(MethodIncompatibility, match="twice"):
        sp.iv_redundancy(fit, ["z3", "z3"])
    with pytest.raises(MethodIncompatibility, match="cluster ids"):
        sp.iv_redundancy(fit, "z3", vce="cluster")


# ----------------------------------------------------------------------
#  Pagan-Hall
# ----------------------------------------------------------------------


def test_pagan_hall_matches_ivhettest(df):
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4); ivhettest, all  (default ivlev)
    out = sp.pagan_hall(_fit(F1, df))
    _close(out["statistic"], 2.576139700923971)
    _close(out["pvalue"], 0.8598509929076317)
    _close(out["ph_normal"], 3.039898645203989)
    _close(out["white_koenker"], 2.770533749471227)
    _close(out["breusch_pagan"], 3.407410013435829)
    assert out["df"] == 6
    # ivhettest, <set> all
    for key, want, dof in (
        ("ivsq", 12.0520057647457, 12),
        ("ivcp", 20.3727701904454, 27),
        ("fitlev", 0.209407416752737, 1),
        ("fitsq", 0.349518101615841, 2),
    ):
        out = sp.pagan_hall(_fit(F1, df), key)
        _close(out["statistic"], want)
        assert out["df"] == dof
    # ivreg2 y x1 x2 (d1 d2 = ...), robust; ivhettest z1 z2, all
    out = sp.pagan_hall(_fit(F2, df, robust="hc1"), ["z1", "z2"], data=df)
    _close(out["statistic"], 1.18809318244492)
    _close(out["pvalue"], 0.552088681221136)


def test_pagan_hall_refusals(df):
    with pytest.raises(MethodIncompatibility, match="ivlev"):
        sp.pagan_hall(_fit(F1, df), "levels")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = sp.iv("y ~ x1 + (d1 ~ z1 + z2 + z3 + z4)", data=df, absorb="g")
    with pytest.raises(MethodIncompatibility, match="absorbed"):
        sp.pagan_hall(fe)
    with pytest.raises(MethodIncompatibility, match="data="):
        sp.pagan_hall(_fit(F1, df), ["z1"])


# ----------------------------------------------------------------------
#  Cumby-Huizinga
# ----------------------------------------------------------------------


def test_cumby_huizinga_iid_matches_ivactest(df):
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4); ivactest -> r(chi2); ivactest, s(3)
    fit = _fit(F1, df)
    out = sp.cumby_huizinga(fit, time="t", data=df)
    _close(out["statistic"], 15.0208773312103)
    _close(out["pvalue"], 0.000106328365949645)
    _close(sp.cumby_huizinga(fit, s=3)["statistic"], 17.4005944072497)
    # actest, lags(2 3) (homoskedastic MA(1) null) needs d_weight='efficient'
    out = sp.cumby_huizinga(fit, q=1, s=2, d_weight="efficient")
    _close(out["statistic"], 5.30698204620209)


def test_cumby_huizinga_robust_matches_actest(df):
    # actest, lags(...) robust after ivreg2 y x1 x2 (d1 = z1 z2 z3 z4)
    fit = _fit(F1, df)
    for q, s, want in (
        (0, 1, 15.0158957665208),
        (0, 3, 18.1315929313614),
        (1, 2, 4.45890300228696),
        (2, 2, 1.36213846444563),
    ):
        out = sp.cumby_huizinga(fit, q, s, vce="robust", d_weight="efficient")
        _close(out["statistic"], want)
    # ivreg2 y x1 x2 (d1 d2 = ...), robust; actest, lags(2 4) robust
    out = sp.cumby_huizinga(_fit(F2, df, robust="hc1"), 1, 3, d_weight="efficient")
    _close(out["statistic"], 5.10945861942326)
    assert out["lags"] == [2, 3, 4]


def test_cumby_huizinga_weights_coincide_when_exactly_identified(df):
    # With as many instruments as regressors the coefficient influence
    # function (Z'X)^-1 Z'u does not depend on the weight matrix.
    fit = _fit("y ~ x1 + x2 + (d1 ~ z1)", df, robust="hc1")
    a = sp.cumby_huizinga(fit, 1, 2, d_weight="estimator")["statistic"]
    b = sp.cumby_huizinga(fit, 1, 2, d_weight="efficient")["statistic"]
    assert a == pytest.approx(b, rel=1e-10)
    # and under i.i.d. errors with q = 0 the two coincide in any model
    fit = _fit(F1, df)
    a = sp.cumby_huizinga(fit, 0, 2, d_weight="estimator")["statistic"]
    b = sp.cumby_huizinga(fit, 0, 2, d_weight="efficient")["statistic"]
    assert a == pytest.approx(b, rel=1e-10)


def test_cumby_huizinga_refusals(df):
    fit = _fit(F1, df)
    with pytest.raises(MethodIncompatibility, match="s = 0"):
        sp.cumby_huizinga(fit, s=0)
    with pytest.raises(MethodIncompatibility, match="q = -1"):
        sp.cumby_huizinga(fit, q=-1)
    with pytest.raises(MethodIncompatibility, match="cluster"):
        sp.cumby_huizinga(_fit(F1, df, cluster="g"))
    with pytest.raises(DataInsufficient, match="lag"):
        sp.cumby_huizinga(fit, q=150, s=60)
    gappy = df.assign(t=np.where(df["t"] > 100, df["t"] + 5, df["t"]))
    with pytest.raises(MethodIncompatibility, match="gaps"):
        sp.cumby_huizinga(fit, time="t", data=gappy)
