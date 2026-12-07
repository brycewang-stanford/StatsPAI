"""``sp.xtrc`` and ``sp.xtmg`` against R plm 2.6.7 and Stata 18.

Data: ``tests/_book_dec05r2_panel_het_data`` (written with
``to_csv(float_format="%.17g")`` and read by R ``read.csv`` / Stata
``import delimited, asdouble``). R: ``p <- pdata.frame(d, index =
c("id", "t"))``. Tolerance 1e-9 relative: both sides solve the same small
linear systems in double precision; Stata ``xtmg, cce`` stores its
cross-sectional averages as floats and agrees to 1e-8 only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_panel_het_data import het_panel, het_panel_unbalanced, swamy_panel

RTOL = 1e-9  # same double-precision linear algebra on both sides
F = "y ~ x1 + x2"


def _close(actual, expected, rtol=RTOL):
    np.testing.assert_allclose(np.asarray(actual, float), expected, rtol=rtol)


def test_xtrc_matches_stata_xtrc():
    # Stata 18: import delimited swamy.csv, asdouble; xtset id t; xtrc y x
    r = sp.xtrc(swamy_panel(), "y ~ x", id="id", time="t")
    _close(r.params[["x", "Intercept"]], [1.4595489593182975, 0.16874171482879208])
    _close(r.std_errors[["x", "Intercept"]], [0.22854963037683468, 0.59384846965527993])
    # e(chi2_c), e(df_chi2c)
    _close(r.model_info["chi2_constancy"], 973.39680469526343)
    assert r.model_info["df_constancy"] == 18


def test_xtrc_swamy_delta_matches_plm_pvcm():
    # R: pvcm(y ~ x, data = p, model = "random") on swamy_panel()
    r = sp.xtrc(swamy_panel(), "y ~ x", id="id", time="t", delta="swamy")
    assert r.model_info["delta_used"] == "swamy"
    _close(r.params[["Intercept", "x"]], [0.16801178999370808, 1.45953930839794488])
    _close(r.std_errors[["Intercept", "x"]], [0.59078471230064977, 0.21927561465614698])
    # m$Delta
    _close(
        r.model_info["delta"].to_numpy(),
        [
            [3.454180959048566368, -0.028479446282271052],
            [-0.028479446282271052, 0.439756235006757035],
        ],
    )


def test_xtrc_unbalanced_matches_plm_and_stata():
    # R: pvcm(y ~ x1 + x2, data = pu, model = "random")  (falls back to S)
    # Stata: xtrc y x1 x2 on the same rows: x1 .74351195914564527 (.18027242490265658)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r = sp.xtrc(het_panel_unbalanced(), F, id="id", time="t", delta="swamy")
    _close(
        r.params[["Intercept", "x1", "x2"]],
        [-0.21991590997387001, 0.74351195914564527, -0.73505773440062816],
    )
    _close(
        r.std_errors[["Intercept", "x1", "x2"]],
        [0.34188281757038058, 0.18027242490265652, 0.10419701959571218],
    )


def test_xtrc_collinear_unit_matches_plm_estimates():
    # z is constant in unit 3: plm gives that coefficient no weight there.
    # R: pvcm(y ~ x1 + z, data = p, model = "random")
    d = het_panel()
    d["z"] = np.where(d["id"] == 3, 1.0, d["x2"])
    with pytest.warns(UserWarning, match="cannot estimate every coefficient"):
        r = sp.xtrc(d, "y ~ x1 + z", id="id", time="t", delta="swamy")
    _close(
        r.params[["Intercept", "x1", "z"]],
        [-0.20032739160771179, 0.72818924352525616, -0.72862792079553540],
    )
    _close(
        r.std_errors[["Intercept", "x1", "z"]],
        [0.334224632508113795, 0.179073655149048133, 0.098728276870221371],
    )


@pytest.mark.parametrize(
    "method, names, coef, se",
    [
        # R: pmg(y ~ x1 + x2, data = p, model = "mg"); Stata xtmg y x1 x2 agrees
        (
            "mg",
            ["Intercept", "x1", "x2"],
            [-0.22881067313468520, 0.69784938533034968, -0.71532920903259611],
            [0.333047493358356206, 0.165991274046217108, 0.072668069592556325],
        ),
        # R: pmg(..., model = "dmg")
        (
            "dmg",
            ["Intercept", "x1", "x2"],
            [-0.045282551177525145, 0.805065848678638507, -0.551005233703461106],
            [0.331009389408927934, 0.141706178534305227, 0.074015047538272788],
        ),
        # R: pmg(..., model = "cmg") (coefficient order: (Intercept), x1, x2,
        # y.bar, x1.bar, x2.bar)
        (
            "cce",
            ["Intercept", "x1", "x2", "y_bar", "x1_bar", "x2_bar"],
            [
                -0.052102456163709031,
                0.844658279586601335,
                -0.579073321444946387,
                0.975270325028883001,
                -0.863712906257702584,
                0.537039736516688682,
            ],
            [
                0.339729500923201311,
                0.131670414283989679,
                0.060973848553482847,
                0.110852941589465001,
                0.145267531642196274,
                0.110498466227252554,
            ],
        ),
        # R: pcce(..., model = "p"); Stata xtdcce2 y x1 x2, cr(y x1 x2)
        # pooled(x1 x2) nocd gives the same digits
        (
            "cce_pooled",
            ["x1", "x2"],
            [0.89573200214367610, -0.56871150534519577],
            [0.130307770853377747, 0.067348125361217079],
        ),
    ],
)
def test_xtmg_balanced_matches_plm(method, names, coef, se):
    r = sp.xtmg(het_panel(), F, id="id", time="t", method=method)
    assert list(r.params.index) == names
    _close(r.params, coef)
    _close(r.std_errors, se)


def test_xtmg_cce_matches_stata_xtmg_cce():
    # Stata 18: xtmg y x1 x2, cce (averages stored as float: 1e-8)
    r = sp.xtmg(het_panel(), F, id="id", time="t", method="cce")
    _close(r.params[["x1", "x2"]], [0.84465827762125678, -0.57907331964682485], 1e-8)
    _close(
        r.std_errors[["x1", "x2"]], [0.13167041469918092, 0.060973848368126242], 1e-8
    )


def test_xtmg_trend_unbalanced_matches_plm():
    # R: pmg(y ~ x1 + x2, data = pu, model = "mg", trend = TRUE)
    r = sp.xtmg(het_panel_unbalanced(), F, id="id", time="t", trend=True)
    _close(
        r.params[["Intercept", "x1", "x2", "trend"]],
        [
            -0.473546749847251425,
            0.718409538481880383,
            -0.746122702570775620,
            0.030565946773099855,
        ],
    )
    _close(
        r.std_errors[["Intercept", "x1", "x2", "trend"]],
        [
            0.292929287399582350,
            0.169911639762755223,
            0.080380349148218774,
            0.018270002360008555,
        ],
    )


def test_xtmg_cce_pooled_unbalanced_both_scalings():
    u = het_panel_unbalanced()
    # R: pcce(y ~ x1 + x2, data = pu, model = "p")
    r = sp.xtmg(u, F, id="id", time="t", method="cce_pooled")
    _close(r.params, [0.91968164974130628, -0.56619503304344476])
    _close(r.std_errors, [0.195580214256266038, 0.092622049964220216])
    # Stata 18: xtdcce2 y x1 x2, cr(y x1 x2) pooled(x1 x2) nocd
    r = sp.xtmg(u, F, id="id", time="t", method="cce_pooled", cce_scaling="unit")
    _close(r.params, [0.91968164974130595, -0.56619503304344476])
    _close(r.std_errors, [0.13563942314135718, 0.064018111931503863])


def test_xtmg_cce_pooled_trend_matches_plm():
    # R: pcce(y ~ x1 + x2, data = p, model = "p", trend = TRUE)
    r = sp.xtmg(het_panel(), F, id="id", time="t", method="cce_pooled", trend=True)
    _close(r.params, [0.90920445097424885, -0.58636315628972391])
    _close(r.std_errors, [0.138237027611624430, 0.072072024440504742])


def test_xtmg_pooltest_matches_plm():
    # R: np <- pvcm(y ~ x1 + x2, data = p, model = "within")
    #    pooltest(plm(y ~ x1 + x2, data = p, model = "pooling"), np)
    #    pooltest(plm(y ~ x1 + x2, data = p, model = "within"), np)
    r = sp.xtmg(het_panel(), F, id="id", time="t")
    pool = r.model_info["pooltest"]
    _close(pool["pooled"]["F"], 10.81852370779813)
    _close(pool["within"]["F"], 4.0517920084091985)
    assert (pool["pooled"]["df1"], pool["pooled"]["df2"]) == (33, 144)
    assert (pool["within"]["df1"], pool["within"]["df2"]) == (22, 144)
    _close(pool["within"]["p"], 1.5616630224793073e-07, rtol=1e-6)  # tail area
