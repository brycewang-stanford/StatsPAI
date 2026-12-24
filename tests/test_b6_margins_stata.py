"""sp.margins against Stata 18 (batch 6 textbook reports).

* G1 (Mitchell ch. 19): after ``sp.svyglm(family='binomial' / 'poisson')``
  margins used the identity link and reported the index coefficient
  (0.0370 for Stata's 0.00839 on nhanes2). svyglm now records its link and
  margins refuses a non-Gaussian fit whose link it cannot read.
* H13 (Cameron-Trivedi, MUS ch. 4): ``margins, eydx()`` of a factor variable
  is ``ln y(level) - ln y(base)`` per row, averaged (``atmeans``: at the
  means); ``eyex()`` / ``dyex()`` are refused for factors, as in Stata.
* C1 (Baum ch. 10): ``margins, vce(unconditional)`` after
  ``tobit ..., vce(robust)`` / ``vce(cluster c)``.

Reference values: ``reference_parity/_fixtures/_generate_b6_margins_Stata.do``
on ``b6_margins_data.csv`` (``_generate_b6_margins_data.py``), Stata 18 MP.
Tolerance 1e-6 relative (the observed gaps are below 1e-7: ML convergence of
the two programs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.postestimation.margins import _response_link

from .reference_parity._intervals import table_follows

FIX = Path(__file__).parent / "reference_parity" / "_fixtures"
RTOL = 1e-6


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "b6_margins_data.csv")


@pytest.fixture(scope="module")
def ref() -> dict:
    out = {}
    text = (FIX / "b6_margins_stata.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        key, value = line.split()
        out[key] = float(value)
    return out


def _check(
    table: pd.DataFrame,
    ref: dict,
    prefix: str,
    col: str = "dy/dx",
    se_rtol: Optional[Dict[str, float]] = None,
    df: Optional[float] = None,
) -> None:
    # the distribution Stata's margins prints after the same model: normal,
    # t(N - K) after regress, t(design df) after svy
    # (test_intervals_margins_parity.py)
    table_follows(table, df)
    rows = table.set_index("variable")
    for name in rows.index:
        est = float(rows.loc[name, col])
        se = float(rows.loc[name, "se"])
        assert est == pytest.approx(ref[f"{prefix}_{name}"], rel=RTOL, abs=1e-12)
        tol = (se_rtol or {}).get(name, RTOL)
        assert se == pytest.approx(ref[f"{prefix}_{name}_se"], rel=tol)


# ---------------------------------------------------------------------------
# G1: margins after svyglm(family='binomial' / 'poisson')
# ---------------------------------------------------------------------------


def _design(d: pd.DataFrame):
    return sp.svydesign(d, weights="pw", strata="st", cluster="psu", nest=True)


@pytest.mark.parametrize(
    "family, y, prefix",
    [("binomial", "yb", "svylogit"), ("poisson", "yc", "svypois")],
)
def test_svyglm_margins_match_stata_svy(data, ref, family, y, prefix):
    fit = sp.svyglm(f"{y} ~ x * C(h) + C(g)", _design(data), family=family)
    assert fit.model_info["link"] == {"binomial": "logit", "poisson": "log"}[family]
    # Stata: svy: logit yb c.x##i.h i.g ; margins, dydx(*)
    _check(sp.margins(fit, data=data), ref, prefix, df=18)
    # Stata: margins h, dydx(x)
    for lev, tag in ((0, "0bn.h"), (1, "1.h")):
        row = sp.margins(fit, data=data, variables=["x"], at={"h": lev}).iloc[0]
        assert row["dy/dx"] == pytest.approx(ref[f"{prefix}_byh_x_{tag}"], rel=RTOL)
        assert row["se"] == pytest.approx(ref[f"{prefix}_byh_x_{tag}_se"], rel=RTOL)
        table_follows(pd.DataFrame([row]), 18)


def test_svyglm_records_sampling_weights_for_averaging(data):
    fit = sp.svyglm("yb ~ x * C(h) + C(g)", _design(data), family="binomial")
    me = sp.margins(fit, data=data, variables=["x"])
    assert me.attrs["weights"] == "pw"
    assert me.attrs["prediction_scale"] == "Pr(y=1)"


def test_svyglm_replicate_design_margins_point_estimate(data):
    # identity: a replicate design changes the variance, not the full-sample
    # fit, so the average marginal effect is the linearised design's
    lin = sp.svyglm("yb ~ x * C(h) + C(g)", _design(data), family="binomial")
    rep = sp.svyglm(
        "yb ~ x * C(h) + C(g)",
        sp.as_svrepdesign(_design(data), type="JKn"),
        family="binomial",
    )
    assert rep.model_info["link"] == "logit"
    a = sp.margins(lin, data=data, variables=["x"])["dy/dx"].iloc[0]
    b = sp.margins(rep, data=data, variables=["x"])["dy/dx"].iloc[0]
    assert b == pytest.approx(a, rel=1e-9)


def test_svyglm_unconditional_refused(data):
    fit = sp.svyglm("yb ~ x * C(h) + C(g)", _design(data), family="binomial")
    with pytest.raises(MethodIncompatibility, match="survey-design"):
        sp.margins(fit, data=data, variables=["x"], vce="unconditional")


class _NoLink:
    """A fit that says it is a binomial GLM but records no link."""

    model_info = {"family": "binomial"}
    data_info: dict = {}


def test_response_link_refuses_unknown_nonlinear_family():
    with pytest.raises(MethodIncompatibility, match="family='binomial'"):
        _response_link(_NoLink())


def test_response_link_gaussian_family_is_identity():
    class Gauss:
        model_info = {"family": "gaussian"}
        data_info: dict = {}

    assert _response_link(Gauss()) == "identity"


# ---------------------------------------------------------------------------
# H13: eydx() with factor variables
# ---------------------------------------------------------------------------


def test_logit_eydx_factor_ame_and_atmeans(data, ref):
    r = sp.logit("yb ~ x + C(h) + x:C(h) + C(g)", data=data, robust="robust")
    # Stata: margins, eydx(*)
    _check(sp.margins(r, data, slope="eydx"), ref, "logit_eydx", "ey/dx")
    # Stata: margins, eydx(h g) atmeans
    mem = sp.margins(r, data, slope="eydx", variables=["h", "g"], method="mem")
    _check(mem, ref, "logit_eydx_mem", "ey/dx")


def test_regress_eydx_factor_at_point_and_average(data, ref):
    r = sp.regress("ypos ~ x + C(h) + x:C(h) + C(g)", data=data, robust="hc1")
    at = sp.margins(
        r, data, slope="eydx", variables=["x", "h", "g"], at={"x": 30, "h": 1, "g": 3}
    )
    _check(at, ref, "ols_eydx_at", "ey/dx", df=594)
    _check(
        sp.margins(r, data, slope="eydx", variables=["h", "g"]),
        ref,
        "ols_eydx",
        "ey/dx",
        df=594,
    )


def test_eydx_factor_is_log_change_at_a_point(data):
    # identity at one point: ln y(1) - ln y(0) of the linear prediction
    r = sp.regress("ypos ~ x + C(h) + C(g)", data=data)
    me = sp.margins(r, data, slope="eydx", variables=["h"], at={"x": 30, "g": 2})
    b = r.params
    y0 = b["Intercept"] + 30 * b["x"] + b["C(g)[T.2]"]
    y1 = y0 + b["C(h)[T.1]"]
    assert me["ey/dx"].iloc[0] == pytest.approx(np.log(y1) - np.log(y0), rel=1e-12)


@pytest.mark.parametrize("slope", ["eyex", "dyex"])
def test_eyex_dyex_refuse_factors_as_stata(data, slope):
    r = sp.logit("yb ~ x + C(h) + C(g)", data=data)
    with pytest.raises(MethodIncompatibility, match=f"option {slope}"):
        sp.margins(r, data, slope=slope, variables=["h"])
    # variables=None leaves the factors out (Stata refuses eyex(*) outright)
    assert sp.margins(r, data, slope=slope)["variable"].tolist() == ["x"]


def test_eydx_factor_refuses_nonpositive_prediction(data):
    d = data.assign(yneg=data["ypos"] - 8.0)
    r = sp.regress("yneg ~ x + C(h)", data=d)
    with pytest.raises(MethodIncompatibility, match="zero or negative"):
        sp.margins(r, d, slope="eydx", variables=["h"])


# ---------------------------------------------------------------------------
# C1: vce='unconditional' after tobit
# ---------------------------------------------------------------------------


# Stata's own delta-method SE of dPr(y>0)/dx (nested numerical derivatives)
# is 9.7e-7 above the analytic one (1.546752894e-3 against 1.546751396e-3,
# test_tobit_pr_slope_analytic); the unconditional SE inherits that gap.
# The factor rows, which need no derivative in x, agree to 1e-10.
_STATA_NUMERIC_X = {"x": 2e-6}


@pytest.mark.parametrize(
    "predict, prefix, se_rtol",
    [("pr(0,.)", "tobit_pr", _STATA_NUMERIC_X), ("e(0,.)", "tobit_e", None)],
)
def test_tobit_unconditional_robust(data, ref, predict, prefix, se_rtol):
    tb = sp.tobit("ycens ~ x + C(h) + C(g)", data=data, ll=0, vce="robust")
    me = sp.margins(tb, data, predict=predict, vce="unconditional")
    assert me.attrs["vce"] == "unconditional"
    _check(me, ref, prefix, se_rtol=se_rtol)


def test_tobit_pr_slope_analytic(data):
    """Known truth: dPr(y>0)/dx = phi(xb/s) b_x / s, its Jacobian in
    (b, ln s) written out, the tobit's own covariance, and the
    unconditional influence ``(g_i - m) / n + G A s_i``."""
    from statspai.postestimation._unconditional import _tobit_scores

    tb = sp.tobit("ycens ~ x + C(h) + C(g)", data=data, ll=0, vce="robust")
    st = tb._ml_state
    # written order (x before the factors), as Stata and R
    assert st["terms"] == ["Intercept", "x", "C(h)[T.1]", "C(g)[T.2]", "C(g)[T.3]"]
    th = st["theta"]
    X = np.column_stack(
        [np.ones(len(data)), data.x, data.h == 1, data.g == 2, data.g == 3]
    ).astype(float)
    s = np.exp(th[-1])
    z = X @ th[:-1] / s
    phi = stats.norm.pdf(z)
    gi = phi * th[1] / s
    Gb = ((-z * phi)[:, None] * X * th[1] / s**2).mean(0)
    Gb[1] += (phi / s).mean()
    G = np.r_[Gb, (gi * (z**2 - 1)).mean()]
    delta = sp.margins(tb, data, predict="pr(0,.)", variables=["x"]).iloc[0]
    assert delta["dy/dx"] == pytest.approx(gi.mean(), rel=1e-9)
    assert delta["se"] == pytest.approx(np.sqrt(G @ st["vcov"] @ G), rel=1e-7)

    y = data.ycens.to_numpy(float)
    low, high = y <= 0, np.zeros(len(y), bool)
    S = _tobit_scores(X, y, th, low, high, 0.0, np.inf)
    # A: inverse negative Hessian (central differences of the scores)
    eps = 1e-5
    H = np.column_stack(
        [
            (
                _tobit_scores(X, y, th + eps * e, low, high, 0.0, np.inf).sum(0)
                - _tobit_scores(X, y, th - eps * e, low, high, 0.0, np.inf).sum(0)
            )
            / (2 * eps)
            for e in np.eye(th.size)
        ]
    )
    A = np.linalg.inv(-(H + H.T) / 2)
    n = len(gi)
    c = (gi - gi.mean()) / n + S @ A @ G
    uncond = sp.margins(
        tb, data, predict="pr(0,.)", variables=["x"], vce="unconditional"
    ).iloc[0]
    assert uncond["se"] == pytest.approx(np.sqrt(n / (n - 1) * c @ c), rel=1e-7)


def test_tobit_unconditional_cluster(data, ref):
    tb = sp.tobit(
        "ycens ~ x + C(h) + C(g)", data=data, ll=0, vce="cluster", cluster="psu"
    )
    me = sp.margins(tb, data, predict="ystar(0,.)", vce="unconditional")
    _check(me, ref, "tobitcl_ystar")


def test_tobit_unconditional_xb_equals_coefficient_se(data):
    # identity: the linear prediction's slope is a coefficient, constant over
    # rows, so its unconditional SE is the coefficient's robust SE
    tb = sp.tobit("ycens ~ x + C(h) + C(g)", data=data, ll=0, vce="robust")
    me = sp.margins(tb, data, variables=["x"], vce="unconditional")
    se_x = tb.detail.set_index("variable").loc["x", "se"]
    assert me["se"].iloc[0] == pytest.approx(se_x, rel=1e-7)


def test_tobit_unconditional_needs_robust_fit(data):
    tb = sp.tobit("ycens ~ x + C(h) + C(g)", data=data, ll=0)
    with pytest.raises(MethodIncompatibility, match="robust or clustered"):
        sp.margins(tb, data, predict="e(0,.)", vce="unconditional")
