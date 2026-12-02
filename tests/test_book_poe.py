"""Problems found replicating Hill, Griffiths and Lim, *Principles of
Econometrics* (5th ed.), against Stata 18 MP.

Every Stata number below was produced by Stata 18 MP on the data the test
builds (the frames were written to CSV, rounded to six decimals so both
programs read the same doubles, and read with ``import delimited ...,
asdouble``). The Stata command is quoted in each docstring.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# ---------------------------------------------------------------------------
# data (fixed seeds; do not change: the Stata numbers belong to these frames)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def choice_data() -> pd.DataFrame:
    """Three outcomes coded 1 / 2 / 3 with 68 / 119 / 213 observations."""
    rng = np.random.default_rng(20261202)
    n = 400
    g = rng.normal(size=n)
    w = rng.normal(size=n)
    eta2 = 0.3 + 0.8 * g - 0.2 * w
    eta3 = 0.9 - 0.6 * g + 0.5 * w
    prob = np.exp(np.column_stack([np.zeros(n), eta2, eta3]))
    prob /= prob.sum(1, keepdims=True)
    u = rng.random(n)
    choice = (u[:, None] > prob.cumsum(1)).sum(1) + 1
    return pd.DataFrame({"choice": choice, "g": np.round(g, 6), "w": np.round(w, 6)})


@pytest.fixture(scope="module")
def series_data() -> dict:
    """One generator, in the order the reference CSVs were written."""
    rng = np.random.default_rng(20261203)
    T = 150
    e = rng.normal(size=T)
    yy = np.zeros(T)
    for t in range(1, T):
        yy[t] = 0.95 * yy[t - 1] + e[t] + 0.4 * e[t - 1]
    near_unit_root = pd.Series(np.round(2 + 0.02 * np.arange(T) + yy, 6), name="y")

    T = 600
    r = np.zeros(T)
    s2 = np.ones(T)
    z = rng.normal(size=T)
    for t in range(1, T):
        s2[t] = 0.1 + 0.08 * r[t - 1] ** 2 + 0.15 * r[t - 1] ** 2 * (r[t - 1] < 0)
        s2[t] += 0.7 * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * z[t]
    returns = pd.Series(np.round(0.5 + r, 6), name="r")

    n = 250
    z1, z2, z3 = rng.normal(size=(3, n))
    x2 = rng.normal(size=n)
    u = rng.normal(size=n)
    x1 = 0.5 * z1 + 0.3 * z2 + 0.2 * z3 + 0.4 * x2 + 0.8 * u + rng.normal(size=n)
    y = 1 + 0.7 * x1 - 0.5 * x2 + u
    iv = pd.DataFrame(
        {
            "y": np.round(y, 6),
            "x1": np.round(x1, 6),
            "x2": np.round(x2, 6),
            "z1": np.round(z1, 6),
            "z2": np.round(z2, 6),
            "z3": np.round(z3, 6),
            "g": np.repeat(np.arange(25), 10),
        }
    )
    return {"y": near_unit_root, "r": returns, "iv": iv}


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# C7: the base outcome of mlogit
# ---------------------------------------------------------------------------

#: ``mlogit choice g w, baseoutcome(1)``: e(b) and sqrt(diag(e(V)))
_MLOGIT_BASE1 = {
    "[2]g": (0.767692998078, 0.178654100511),
    "[2]w": (-0.107034005086, 0.163965869457),
    "[2]_cons": (0.329596326897, 0.172036025507),
    "[3]g": (-0.552651571503, 0.162052573025),
    "[3]w": (0.653502318992, 0.156348039468),
    "[3]_cons": (1.018350360981, 0.150115235480),
}
#: ``mlogit choice g w``: Stata takes the most frequent outcome, 3
_MLOGIT_DEFAULT = {
    "[1]g": 0.552651571503,
    "[1]w": -0.653502318992,
    "[1]_cons": -1.018350360981,
    "[2]g": 1.320344569580,
    "[2]w": -0.760536324079,
    "[2]_cons": -0.688754034085,
}
# Stata stops at its default tolerance, 3e-8 away from the optimum here
_MLOGIT_RTOL = 1e-6


def test_mlogit_base_value_is_stata_baseoutcome(choice_data):
    """``mlogit choice g w, baseoutcome(1)`` (Stata 18): ``base_value=1``."""
    fit = sp.mlogit("choice ~ g + w", data=choice_data, base_value=1)
    assert fit.model_info["base_category"] == 1
    assert fit.model_info["base_position"] == 0
    for name, (b, se) in _MLOGIT_BASE1.items():
        assert fit.params[name] == pytest.approx(b, rel=_MLOGIT_RTOL)
        assert fit.std_errors[name] == pytest.approx(se, rel=_MLOGIT_RTOL)


def test_mlogit_base_most_frequent_is_stata_default(choice_data):
    """``mlogit choice g w`` (Stata 18): e(baseout) = 3, the largest group."""
    fit = sp.mlogit("choice ~ g + w", data=choice_data, base="most_frequent")
    assert fit.model_info["base_category"] == 3
    for name, b in _MLOGIT_DEFAULT.items():
        assert fit.params[name] == pytest.approx(b, rel=_MLOGIT_RTOL)


def test_mlogit_most_frequent_tie_takes_the_first(choice_data):
    """With outcomes 2 and 3 tied at 119 observations ``mlogit choice g w``
    reports e(baseout) = 2 (Stata 18, the first 94 rows with choice == 3
    dropped)."""
    drop = choice_data.index[choice_data.choice == 3][:94]
    tied = choice_data.drop(drop)
    assert tied.choice.value_counts().to_dict() == {2: 119, 3: 119, 1: 68}
    fit = sp.mlogit("choice ~ g + w", data=tied, base="most_frequent")
    assert fit.model_info["base_category"] == 2


def test_mlogit_base_is_a_position_and_says_so(choice_data):
    """``base=1`` is the second category (value 2); the result names it."""
    fit = sp.mlogit("choice ~ g + w", data=choice_data, base=1)
    assert fit.model_info["base_category"] == 2
    assert fit.model_info["base_position"] == 1
    same = sp.mlogit("choice ~ g + w", data=choice_data, base_value=2)
    np.testing.assert_allclose(same.params.to_numpy(), fit.params.to_numpy())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base": 3},  # a value, not a position
        {"base": -1},
        {"base": 1.0},
        {"base": True},
        {"base": "1"},
        {"base_value": 7},
        {"base_value": "1"},  # the text "1" is not the number 1
        {"base": 1, "base_value": 2},
    ],
)
def test_mlogit_refuses_a_base_that_names_no_category(choice_data, kwargs):
    with pytest.raises(ValueError):
        sp.mlogit("choice ~ g + w", data=choice_data, **kwargs)


def test_stata_mlogit_translation_uses_statas_base(choice_data):
    """``sp.stata`` reproduces e(baseout) of ``mlogit choice g w`` (3) and of
    ``mlogit choice g w, baseoutcome(1)`` (1), with Stata's coefficients."""
    default = _quiet(sp.stata, "mlogit choice g w", data=choice_data)
    assert default.model_info["base_category"] == 3
    for name, b in _MLOGIT_DEFAULT.items():
        assert default.params[name] == pytest.approx(b, rel=_MLOGIT_RTOL)

    for line in (
        "mlogit choice g w, baseoutcome(1)",
        "mlogit choice g w, base(1)",
        "mlogit choice g w, b(1)",
    ):
        named = _quiet(sp.stata, line, data=choice_data)
        assert named.model_info["base_category"] == 1, line
        for name, (b, _) in _MLOGIT_BASE1.items():
            assert named.params[name] == pytest.approx(b, rel=_MLOGIT_RTOL)


def test_from_stata_mlogit_writes_the_base_out():
    assert sp.from_stata("mlogit y x, baseoutcome(1)")["arguments"] == {
        "formula": "y ~ x",
        "base_value": 1,
    }
    assert sp.from_stata("mlogit y x")["arguments"] == {
        "formula": "y ~ x",
        "base": "most_frequent",
    }
    # a value label cannot be mapped without the data: not silently dropped
    labelled = sp.from_stata("mlogit y x, baseoutcome(low)")
    assert labelled["untranslated_options"] == ["baseoutcome"]


def test_stata_mlogit_unknown_baseoutcome_is_refused(choice_data):
    """Stata: ``mlogit choice g w, baseoutcome(7)`` -> "basecategory not
    found"."""
    with pytest.raises(ValueError, match="not a category"):
        _quiet(sp.stata, "mlogit choice g w, baseoutcome(7)", data=choice_data)


# ---------------------------------------------------------------------------
# C5: covariance matrix of the time-series fits
# ---------------------------------------------------------------------------

# Stata's ``arch`` and sp.garch stop at slightly different points of a flat
# likelihood (both at ll = -750.646747037), so estimates agree to ~2e-5.
_GARCH_RTOL = 1e-4


@pytest.mark.parametrize(
    "vce, persistence_se, uncond_se, chi2",
    [
        ("oim", 0.04290252716, 0.14748057338, 23.59117511563),
        ("opg", 0.03817369128, 0.15299056470, 28.67859104151),
    ],
)
def test_garch_lincom_nlcom_test_match_stata(
    series_data, vce, persistence_se, uncond_se, chi2
):
    """``arch r, arch(1) garch(1) vce(oim|opg)`` followed by
    ``lincom [ARCH]L.arch + [ARCH]L.garch``,
    ``nlcom _b[ARCH:_cons]/(1 - _b[ARCH:L.arch] - _b[ARCH:L.garch])`` and
    ``test [ARCH]L.arch = [ARCH]L.garch`` (Stata 18)."""
    fit = _quiet(sp.garch, series_data["r"], vce=vce)
    np.testing.assert_allclose(
        np.sqrt(np.diag(fit.vcov)), fit.std_errors.to_numpy(), rtol=1e-12
    )
    assert list(fit.vcov.index) == list(fit.params.index)

    lin = sp.lincom(fit, "alpha[1] + beta[1]")
    assert lin["estimate"] == pytest.approx(0.90367425816, rel=_GARCH_RTOL)
    assert lin["se"] == pytest.approx(persistence_se, rel=_GARCH_RTOL)

    nl = sp.nlcom(fit, "omega / (1 - _b[alpha[1]] - _b[beta[1]])")
    assert nl["estimate"] == pytest.approx(0.81016521479, rel=_GARCH_RTOL)
    assert nl["se"] == pytest.approx(uncond_se, rel=_GARCH_RTOL)

    joint = sp.test(fit, "alpha[1] = beta[1]")
    assert joint["distribution"] == "chi2"
    assert joint["chi2"] == pytest.approx(chi2, rel=_GARCH_RTOL)


def test_tgarch_stata_arch_coefficient_from_gjr(series_data):
    """``arch r, arch(1) garch(1) tarch(1) vce(oim)`` (Stata 18): L.arch =
    .23831749672 (.06823158545), L.tarch = -.14226954854 (.06966605992).
    Stata's threshold term sits on positive shocks, so its ``arch`` is
    ``alpha + gamma`` of the GJR form and needs cov(alpha, gamma)."""
    fit = _quiet(sp.garch, series_data["r"], model="gjr")
    arch = sp.lincom(fit, "alpha[1] + gamma[1]")
    assert arch["estimate"] == pytest.approx(0.23831749672, rel=_GARCH_RTOL)
    assert arch["se"] == pytest.approx(0.06823158545, rel=_GARCH_RTOL)
    tarch = sp.lincom(fit, "-gamma[1]")
    assert tarch["estimate"] == pytest.approx(-0.14226954854, rel=_GARCH_RTOL)
    assert tarch["se"] == pytest.approx(0.06966605992, rel=_GARCH_RTOL)


def test_var_cross_equation_restrictions_match_stata(series_data):
    """``var x1 x2, lags(1)`` (rows in file order as time), then
    ``lincom [x1]L.x2 + [x2]L.x1`` -> .210369124393 (.111259265412) and
    ``test [x1]L.x2 = [x2]L.x1`` -> chi2(1) = .564310069284 (Stata 18)."""
    fit = sp.var(series_data["iv"][["x1", "x2"]], lags=1)
    np.testing.assert_allclose(
        np.sqrt(np.diag(fit.vcov)), fit.std_errors.to_numpy(), rtol=1e-12
    )
    lin = sp.lincom(fit, "_b[x1:L1.x2] + _b[x2:L1.x1]")
    assert lin["estimate"] == pytest.approx(0.210369124393, rel=1e-9)
    assert lin["se"] == pytest.approx(0.111259265412, rel=1e-9)
    joint = sp.test(fit, "_b[x1:L1.x2] = _b[x2:L1.x1]")
    assert joint["chi2"] == pytest.approx(0.564310069284, rel=1e-9)


@pytest.mark.parametrize("vce", ["opg", "oim"])
@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_arima_vcov_is_the_matrix_behind_its_standard_errors(series_data, vce, scale):
    """Identity: ``diag(vcov) == se ** 2``, in the units of the series, and
    a two-coefficient ``lincom`` is ``sqrt(c' V c)``."""
    y = series_data["y"].to_numpy() * scale
    fit = _quiet(sp.arima, y, order=(1, 0, 1), vce=vce)
    assert list(fit.vcov.index) == list(fit.params.index)
    np.testing.assert_allclose(
        np.sqrt(np.diag(fit.vcov)), fit.std_errors.to_numpy(), rtol=1e-8
    )
    V = fit.vcov
    want = np.sqrt(
        V.loc["ar.L1", "ar.L1"] + V.loc["ma.L1", "ma.L1"] + 2 * V.loc["ar.L1", "ma.L1"]
    )
    got = sp.lincom(fit, "_b[ar.L1] + _b[ma.L1]")
    assert got["se"] == pytest.approx(want, rel=1e-10)
    assert got["estimate"] == pytest.approx(
        fit.params["ar.L1"] + fit.params["ma.L1"], rel=1e-12
    )


def test_ardl_result_takes_lincom_like_its_ols_fit(series_data):
    """Identity: the ARDL result and the OLS fit it wraps give one answer."""
    frame = series_data["iv"][["x1", "x2"]]
    fit = _quiet(sp.ardl, data=frame, y="x1", x=["x2"], lags=1)
    names = list(fit.params.index)
    assert len(names) >= 3
    expr = f"_b[{names[1]}] + _b[{names[2]}]"
    got = sp.lincom(fit, expr)
    c = np.zeros(len(names))
    c[1] = c[2] = 1.0
    V = np.asarray(fit.model.data_info["var_cov"], dtype=float)
    assert got["se"] == pytest.approx(float(np.sqrt(c @ V @ c)), rel=1e-12)


# ---------------------------------------------------------------------------
# C2 / C4: nlcom on long expressions, lincom with parentheses
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ols_fit(series_data):
    return sp.regress("y ~ x1 + x2 + z1 + x1:x2", data=series_data["iv"])


@pytest.mark.parametrize(
    "expression, estimate, se",
    [
        # lincom 2*(x1 + x2) - z1
        ("2*(x1 + x2) - z1", 1.092598103671, 0.140125746703),
        # lincom 100*(x1 + c.x1#c.x2*16)   (the form of POE5 example 7.6)
        ("100*(x1 + x1:x2*16)", 164.238323619457, 56.053152737774),
        # lincom (x1 - x2)/2 + _cons
        ("(x1 - x2)/2 + _cons", 1.933265559845, 0.067483965891),
    ],
)
def test_lincom_parentheses_match_stata(ols_fit, expression, estimate, se):
    """``regress y x1 x2 z1 c.x1#c.x2`` then ``lincom <expression>`` (Stata
    18, on the IV frame)."""
    out = sp.lincom(ols_fit, expression)
    assert out["estimate"] == pytest.approx(estimate, rel=1e-10)
    assert out["se"] == pytest.approx(se, rel=1e-10)
    assert out["distribution"] == "t" and out["df"] == 245


@pytest.mark.parametrize(
    "grouped, flat",
    [
        ("-(x1 - (x2 - z1))*3/(2*3)", "-0.5*x1 + 0.5*x2 - 0.5*z1"),
        ("((x1))", "x1"),
        ("(1 + 2)*x1 - (x2)", "3*x1 - x2"),
        ("3 - (x1 - 1)", "4 - x1"),
        ("(Intercept) + (x1)", "_cons + x1"),
        ("_b[x1:x2] + (x1)", "x1:x2 + x1"),
    ],
)
def test_lincom_parentheses_expand_to_the_flat_form(ols_fit, grouped, flat):
    a, b = sp.lincom(ols_fit, grouped), sp.lincom(ols_fit, flat)
    assert a["estimate"] == pytest.approx(b["estimate"], rel=1e-12)
    assert a["se"] == pytest.approx(b["se"], rel=1e-12)


def test_test_accepts_a_parenthesised_side(ols_fit):
    a = sp.test(ols_fit, "2*(x1 + x2) = z1")
    b = sp.test(ols_fit, "2*x1 + 2*x2 = z1")
    assert a["statistic"] == pytest.approx(b["statistic"], rel=1e-12)


@pytest.mark.parametrize(
    "expression",
    ["(x1)*(x2)", "x1/(x2)", "exp(x1)", "(x1 + x2)**2", "x1**2", "2*(x1+x2)*(z1)"],
)
def test_lincom_refuses_nonlinear_and_points_to_nlcom(ols_fit, expression):
    with pytest.raises(MethodIncompatibility) as info:
        sp.lincom(ols_fit, expression)
    assert "nlcom" in str(info.value)


@pytest.mark.parametrize(
    "expression", ["(x1 + x2", "x1 + x2)", "()", "2(x1 + x2)", "(x1 + x2)x1"]
)
def test_lincom_refuses_malformed_parentheses(ols_fit, expression):
    with pytest.raises(MethodIncompatibility):
        sp.lincom(ols_fit, expression)


def test_lincom_deep_nesting_does_not_recurse(ols_fit):
    deep = sp.lincom(ols_fit, "(" * 3000 + "x1" + ")" * 3000)
    assert deep["estimate"] == pytest.approx(float(ols_fit.params["x1"]), rel=1e-12)


def test_nlcom_ratio_matches_stata(ols_fit):
    """``nlcom _b[x1]/_b[x2]`` after the regression above (Stata 18):
    -1.607541111306 (.122076191980; Stata differentiates numerically)."""
    out = sp.nlcom(ols_fit, "x1 / x2")
    assert out["estimate"] == pytest.approx(-1.607541111306, rel=1e-10)
    assert out["se"] == pytest.approx(0.122076191980, rel=1e-8)


@pytest.mark.parametrize("n_terms", [1080, 20000])
def test_nlcom_long_flat_sum_does_not_recurse(ols_fit, n_terms):
    """A sample average written out term by term (POE5 example 2.6 has
    1,080 terms) used to raise RecursionError. The average of ``n`` copies
    of a ratio is the ratio."""
    one = sp.nlcom(ols_fit, "x1 / x2")
    chain = " + ".join([f"(x1 / x2) / {n_terms}"] * n_terms)
    out = sp.nlcom(ols_fit, chain)
    assert out["estimate"] == pytest.approx(one["estimate"], rel=1e-10)
    assert out["se"] == pytest.approx(one["se"], rel=1e-10)


def test_nlcom_deep_nesting_does_not_recurse(ols_fit):
    one = sp.nlcom(ols_fit, "x1 / x2")
    out = sp.nlcom(ols_fit, "(" * 5000 + "x1 / x2" + ")" * 5000)
    assert out["estimate"] == pytest.approx(one["estimate"], rel=1e-12)


def _python_value(expression: str, a: float, b: float, c: float) -> float:
    import math

    names = {"a": a, "b": b, "c": c, "exp": math.exp, "ln": math.log}
    return float(eval(expression, {"__builtins__": {}}, names))  # test-only


@pytest.mark.parametrize(
    "expression",
    [
        "-a**2",
        "2**-1*a",
        "a**-b",
        "a**b**0.5",
        "a - b - c",
        "a / b / c",
        "a / (b / c)",
        "2*-a**2",
        "a - - -b",
        "2**3**2*a",
        "-2**2 + a",
        "a*(b + c)**2/3 - 1",
        "exp(-a)*ln(c) + 1e-3*a + .5*b + 2.*c",
    ],
)
def test_nlcom_precedence_is_pythons(expression):
    """Identity: value and gradient equal Python's reading of the same
    arithmetic (precedence, right-associative ``**``, signs)."""
    from statspai.postestimation.nlcom import _evaluate

    beta = np.array([0.7, 1.3, 2.1])
    value, grad = _evaluate(expression, beta, {"a": 0, "b": 1, "c": 2}, expression)
    assert value == pytest.approx(_python_value(expression, *beta), rel=1e-12)
    for i in range(3):
        h = np.zeros(3)
        h[i] = 1e-6
        slope = (
            _python_value(expression, *(beta + h))
            - _python_value(expression, *(beta - h))
        ) / 2e-6
        assert grad[i] == pytest.approx(slope, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize(
    "expression",
    ["", "x1 +", "x1 x2", "2x1", "(x1", "x1)", "exp()", "exp(x1, x2)", "foo(x1)",
     "x1 = x2", "x1 $ x2", "nope + 1", "x1 / (x2 - x2)"],
)  # fmt: skip
def test_nlcom_refuses_what_is_not_an_expression(ols_fit, expression):
    with pytest.raises(MethodIncompatibility):
        sp.nlcom(ols_fit, expression)


# ---------------------------------------------------------------------------
# C8: sp.liml(small=)
# ---------------------------------------------------------------------------

#: ``ivregress liml y x2 (x1 = z1 z2 z3) [, vce() small]``: se of x1, x2, _cons
_LIML_SE = {
    ("nonrobust", False): (0.101559723911, 0.086049782067, 0.066028367099),
    ("robust", False): (0.101193141298, 0.078014321264, 0.065999835324),
    ("cluster", False): (0.086824595336, 0.079180331740, 0.070733684545),
    ("nonrobust", True): (0.102174621903, 0.086570774408, 0.066428138867),
    ("robust", True): (0.101805819800, 0.078486662540, 0.066399434345),
    ("cluster", True): (0.088973023328, 0.081139606533, 0.072483951590),
}


@pytest.mark.parametrize("key", list(_LIML_SE))
def test_liml_small_matches_ivregress(series_data, key):
    """``ivregress liml y x2 (x1 = z1 z2 z3)`` with ``vce(robust)`` /
    ``vce(cluster g)`` and with / without ``small`` (Stata 18): b[x1] =
    .742976946396, kappa = 1.004794106355."""
    robust, small = key
    fit = sp.liml(
        data=series_data["iv"],
        y="y",
        x_endog=["x1"],
        x_exog=["x2"],
        z=["z1", "z2", "z3"],
        robust=robust,
        cluster="g" if robust == "cluster" else None,
        small=small,
    )
    assert fit.params["x1"] == pytest.approx(0.742976946396, rel=1e-10)
    assert fit.model_info["kappa"] == pytest.approx(1.004794106355, rel=1e-10)
    got = [fit.std_errors[n] for n in ("x1", "x2", "Intercept")]
    np.testing.assert_allclose(got, _LIML_SE[key], rtol=1e-9)
    assert fit.model_info["small"] is small


def test_liml_default_is_small(series_data):
    kw = dict(
        data=series_data["iv"], y="y", x_endog=["x1"], x_exog=["x2"], z=["z1", "z2"]
    )
    default, small = sp.liml(**kw), sp.liml(**kw, small=True)
    np.testing.assert_array_equal(
        default.std_errors.to_numpy(), small.std_errors.to_numpy()
    )
    np.testing.assert_array_equal(default.pvalues.to_numpy(), small.pvalues.to_numpy())


def test_liml_large_sample_inference_is_z_and_carries_its_covariance(series_data):
    """``ivregress liml y x2 (x1 = z1 z2 z3)`` then ``lincom x1 + x2``:
    .228691548442 (.083102279761), z, p = .005924541902 (Stata 18)."""
    fit = sp.liml(
        data=series_data["iv"],
        y="y",
        x_endog=["x1"],
        x_exog=["x2"],
        z=["z1", "z2", "z3"],
        small=False,
    )
    out = sp.lincom(fit, "x1 + x2")
    assert out["distribution"] == "z"
    assert out["estimate"] == pytest.approx(0.228691548442, rel=1e-10)
    assert out["se"] == pytest.approx(0.083102279761, rel=1e-9)
    assert out["pvalue"] == pytest.approx(0.005924541902, rel=1e-8)


def test_liml_small_refusals(series_data):
    kw = dict(
        data=series_data["iv"], y="y", x_endog=["x1"], x_exog=["x2"], z=["z1", "z2"]
    )
    with pytest.raises(MethodIncompatibility):
        sp.liml(**kw, small="no")
    with pytest.raises(MethodIncompatibility):
        sp.liml(**kw, robust="many_weak", small=False)


# ---------------------------------------------------------------------------
# C9: DF-GLS on the common sample of the largest lag
# ---------------------------------------------------------------------------

#: ``dfgls y, maxlag(4)`` / ``dfgls y, maxlag(4) notrend``: r(results)[, DFGLS]
_DFGLS = {
    "ct": {1: -3.085947134, 2: -2.573376357, 3: -2.760348019, 4: -2.820989529},
    "c": {1: -2.798489564, 2: -2.340692678, 3: -2.491825387, 4: -2.529136462},
}


@pytest.mark.parametrize("trend", ["ct", "c"])
def test_dfgls_common_sample_matches_stata(series_data, trend):
    """``tsset t`` / ``dfgls y, maxlag(4) [notrend]`` (Stata 18): every lag
    order on the 145 observations the fourth lag leaves."""
    y = series_data["y"]
    for lag, want in _DFGLS[trend].items():
        out = _quiet(
            sp.unitroot,
            y,
            test="dfgls",
            trend=trend,
            lags=lag,
            max_lags=4,
            common_sample=True,
        )
        assert out.statistic == pytest.approx(want, rel=1e-8), lag
        assert out.n_obs == 145
        assert out.lags == lag
    table = out.lag_table
    assert list(table.index) == [0, 1, 2, 3, 4]
    for lag, want in _DFGLS[trend].items():
        assert table.loc[lag, "statistic"] == pytest.approx(want, rel=1e-8)
    assert (table["n_obs"] == 145).all()


def test_dfgls_default_sample_is_unchanged_and_agrees_at_the_largest_lag(series_data):
    y = series_data["y"]
    own = _quiet(sp.unitroot, y, test="dfgls", trend="ct", lags=1)
    assert own.n_obs == 148 and own.lag_table is None
    # max_lags alone does not change a fixed-lag test
    with_max = _quiet(sp.unitroot, y, test="dfgls", trend="ct", lags=1, max_lags=4)
    assert with_max.statistic == own.statistic
    top = _quiet(sp.unitroot, y, test="dfgls", trend="ct", lags=4)
    assert top.statistic == pytest.approx(_DFGLS["ct"][4], rel=1e-8)


def test_common_sample_refusals(series_data):
    y = series_data["y"]
    with pytest.raises(MethodIncompatibility, match="max_lags"):
        sp.unitroot(y, test="dfgls", lags=1, common_sample=True)
    with pytest.raises(MethodIncompatibility, match="max_lags"):
        sp.unitroot(y, test="dfgls", lags=3, max_lags=2, common_sample=True)
    with pytest.raises(MethodIncompatibility):
        sp.unitroot(y, test="pp", common_sample=True)
    with pytest.raises(MethodIncompatibility):
        sp.unitroot(y, test="adf", lags=1, max_lags=2, common_sample="yes")


def test_stata_dfgls_translation(series_data):
    """``dfgls y, maxlag(4)`` -> the maxlag row, the others in lag_table."""
    out = sp.from_stata("dfgls y, maxlag(4)")
    assert out["arguments"] == {
        "y": "y",
        "test": "dfgls",
        "trend": "ct",
        "lags": 4,
        "max_lags": 4,
        "common_sample": True,
    }
    assert sp.from_stata("dfgls y, max(4) not")["arguments"]["trend"] == "c"
    assert sp.from_stata("dfgls y")["ok"] is False  # Schwert's rule needs T

    frame = pd.DataFrame({"y": series_data["y"]})
    ran = _quiet(sp.stata, "dfgls y, maxlag(4)", data=frame)
    assert ran.statistic == pytest.approx(_DFGLS["ct"][4], rel=1e-8)
    assert ran.lag_table.loc[1, "statistic"] == pytest.approx(_DFGLS["ct"][1], rel=1e-8)


# ---------------------------------------------------------------------------
# C3e: xttest0
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def panel_data() -> pd.DataFrame:
    rng = np.random.default_rng(20261204)
    n, t = 60, 5
    frame = pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, n + 1), t),
            "t": np.tile(np.arange(1, t + 1), n),
            "x": np.round(rng.normal(size=n * t), 6),
        }
    )
    frame["y"] = np.round(
        1
        + 0.5 * frame.x
        + 0.3 * np.repeat(rng.normal(size=n), t)
        + rng.normal(size=n * t),
        6,
    )
    return frame


def test_xttest0_runs_in_a_session_and_from_stata_names_the_method(panel_data):
    """``xtset id t`` / ``xtreg y x, re`` / ``xttest0`` (Stata 18):
    chibar2(01) = r(lm) = 7.604331435091."""
    out = _quiet(sp.stata, "xtset id t\nxtreg y x, re\nxttest0", data=panel_data)
    assert float(out["statistic"]) == pytest.approx(7.604331435091, rel=1e-10)

    single = sp.from_stata("xttest0")
    assert single["ok"] is False
    assert "bp_lm_test" in single["error"]
    assert single["statspai_functions"] == ["panel"]
