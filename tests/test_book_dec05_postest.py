"""Post-estimation fixes from the December 2026 book problem reports.

Reference numbers come from Stata 18 (``import delimited ..., asdouble`` of
the data built here) and R marginaleffects 0.32.0; the command is next to
each number. Data are simulated with fixed seeds, rounded as written to the
CSV the reference software read.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIWarning
from statspai.postestimation._covariance import coefficient_covariance

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def _ordinal() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 400
    age = rng.uniform(20, 80, n).round()
    inc = rng.uniform(5, 150, n).round(1)
    fem = rng.integers(0, 2, n).astype(float)
    eta = 0.08 * age - 0.0007 * age**2 + 0.015 * inc - 0.3 * fem
    u = rng.logistic(size=n)
    y = np.digitize(eta + u, [0.5, 1.8, 3.2]) + 1
    return pd.DataFrame(
        {"y": y, "age": age, "agesq": age**2, "inc": inc, "female": fem}
    )


def _margins_data() -> pd.DataFrame:
    rng = np.random.default_rng(1205)
    n = 250
    x = rng.uniform(1, 5, n).round(3)
    z = rng.normal(10, 2, n).round(3)
    g = rng.integers(1, 4, n)
    yl = (
        2 + 0.8 * x + 0.3 * z + 0.5 * (g == 2) - 0.4 * (g == 3) + rng.normal(size=n)
    ).round(4)
    p = 1 / (1 + np.exp(-(-3 + 0.6 * x + 0.15 * z + 0.4 * (g == 2))))
    yb = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"yl": yl, "yb": yb, "x": x, "z": z, "g": g})


def _treatment_data() -> pd.DataFrame:
    rng = np.random.default_rng(51205)
    n = 300
    x = rng.normal(size=n).round(4)
    z = rng.uniform(0, 10, n).round(3)
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.4 * x - 0.1 * z + 0.3)))).astype(int)
    p = 1 / (1 + np.exp(-(-0.5 + 0.7 * d + 0.5 * x + 0.08 * z)))
    y = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"y": y, "d": d, "x": x, "z": z})


def _quadratic() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    age = rng.uniform(20, 80, 120).round(2)
    y = (age * 0.5 - 0.004 * age**2 + rng.normal(size=120)).round(4)
    return pd.DataFrame({"age": age, "y": y})


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ids = np.repeat(np.arange(1, 41), 5)
    t = np.tile(np.arange(1, 6), 40)
    grp = np.repeat(rng.integers(1, 4, 40), 5)
    u = np.repeat(rng.normal(0, 2, 40), 5)
    y = (
        300
        + 10 * (grp == 2)
        - 5 * (grp == 3)
        + 2 * t
        + 1.5 * t * (grp == 2)
        + u
        + rng.normal(0, 3, 200)
    ).round(4)
    return pd.DataFrame({"id": ids, "t": t, "group": grp, "y": y})


# ---------------------------------------------------------------------------
# long-freese A4: margins SE after ologit with a large-scale regressor
# ---------------------------------------------------------------------------


def test_ologit_margins_se_scale_invariant_matches_stata():
    d = _ordinal()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.ologit("y ~ age + agesq + inc + female", data=d)
        out = sp.margins(m, d, variables=["age", "inc"])
    # Stata 18: ologit y age agesq inc female
    #   forvalues c = 1/4: margins, dydx(age inc) predict(outcome(`c'))
    se_age = [
        2.900454346692e-03,
        3.147451724828e-03,
        2.201022473625e-03,
        8.107990427957e-03,
    ]
    se_inc = [
        2.662851782273e-04,
        2.316457683564e-04,
        1.754125801091e-04,
        4.012350674402e-04,
    ]
    b_inc = [
        -1.418694964691e-03,
        -1.553842196310e-03,
        -1.074726628728e-03,
        4.047263789728e-03,
    ]
    # the old fixed step (agesq ~ 6400) was off by up to 2.3e-4 relative;
    # 1e-6 leaves room for Stata's own numerical derivatives
    np.testing.assert_allclose(out["se"].to_numpy()[:4], se_age, rtol=1e-6)
    np.testing.assert_allclose(out["se"].to_numpy()[4:], se_inc, rtol=1e-6)
    np.testing.assert_allclose(out["dy/dx"].to_numpy()[4:], b_inc, rtol=1e-6)


def test_ologit_margins_se_invariant_to_regressor_units():
    d = _ordinal()
    d2 = d.assign(agesq=d.agesq / 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.margins(sp.ologit("y ~ age + agesq + inc + female", data=d), d, ["inc"])
        b = sp.margins(
            sp.ologit("y ~ age + agesq + inc + female", data=d2), d2, ["inc"]
        )
    # rescaling a regressor is a reparametrisation: the margins and their
    # SEs are the same up to the optimiser's tolerance
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-6)


# ---------------------------------------------------------------------------
# long-freese B6, barrett A1 / B2: avg_comparisons
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def treat_fit():
    d = _treatment_data()
    return d, sp.logit("y ~ d + x + z", data=d)


def test_avg_comparisons_numpy_scalar_change(treat_fit):
    d, m = treat_fit
    # R: avg_comparisons(m, variables = list(z = 5))
    out = sp.avg_comparisons(m, {"z": np.float32(5)})
    assert out["contrast"].iloc[0] == "+5"
    assert out["estimate"].iloc[0] == pytest.approx(0.0850795718949, rel=1e-8)
    # R's Jacobian is numerical (step 1e-8): agreement to ~1e-6
    assert out["std_error"].iloc[0] == pytest.approx(0.0468505126365, rel=1e-5)
    pair = sp.avg_comparisons(m, {"z": (np.int64(0), np.float32(5))})
    assert pair["contrast"].iloc[0] == "5 - 0"


def test_avg_comparisons_bool_change_still_refused(treat_fit):
    _, m = treat_fit
    with pytest.raises(MethodIncompatibility):
        sp.avg_comparisons(m, {"z": True})


@pytest.mark.parametrize(
    "arm, est, se",
    [
        # R: avg_comparisons(m, variables = "d", newdata = subset(d, d == 1))
        (1, 0.214416743834, 0.0579308268736),
        # R: avg_comparisons(m, variables = "d", newdata = subset(d, d == 0))
        (0, 0.217233658167, 0.0583435601352),
    ],
)
def test_avg_comparisons_binary_on_one_arm(treat_fit, arm, est, se):
    d, m = treat_fit
    out = sp.avg_comparisons(m, "d", newdata=d[d.d == arm])
    assert out["contrast"].iloc[0] == "1 - 0"
    assert out["estimate"].iloc[0] == pytest.approx(est, rel=1e-8)
    assert out["std_error"].iloc[0] == pytest.approx(se, rel=1e-5)


def test_avg_comparisons_lnoravg_matches_r(treat_fit):
    _, m = treat_fit
    # R: avg_comparisons(m, variables = "d", comparison = "lnoravg")
    out = sp.avg_comparisons(m, "d", comparison="lnoravg")
    assert out["contrast"].iloc[0] == "ln(odds(1) / odds(0))"
    assert out["estimate"].iloc[0] == pytest.approx(0.88886491742, rel=1e-9)
    assert out["std_error"].iloc[0] == pytest.approx(0.249119477188, rel=1e-5)
    # averaged, 'lnor' means 'lnoravg' (R gives the same row)
    same = sp.avg_comparisons(m, "d", comparison="lnor")
    assert same["estimate"].iloc[0] == pytest.approx(out["estimate"].iloc[0])


def test_unit_lnor_of_logit_is_the_coefficient(treat_fit):
    _, m = treat_fit
    out = sp.comparisons(m, "d", comparison="lnor")
    # identity: under a logit model logit(p1) - logit(p0) = b_d in every
    # row, and its delta-method SE is se(b_d)
    np.testing.assert_allclose(out["estimate"], m.params["d"], rtol=1e-10)
    np.testing.assert_allclose(out["std_error"], m.std_errors["d"], rtol=1e-8)


def test_lnor_refuses_non_probabilities():
    d = _margins_data()
    fit = sp.regress("yl ~ x + z", data=d)
    with pytest.raises(MethodIncompatibility):
        sp.avg_comparisons(fit, "x", comparison="lnoravg")


# ---------------------------------------------------------------------------
# baum C1: elasticities
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def logit_fit():
    d = _margins_data()
    return d, sp.logit("yb ~ x + I(x**2) + z + C(g)", data=d)


# Stata 18: logit yb c.x##c.x z i.g ; margins, <slope>(x z) [atmeans]
_ELASTICITY = {
    ("eyex", "ame"): [
        (6.328862987560e-01, 1.257822547728e-01),
        (3.900296520698e-01, 2.631589970052e-01),
    ],
    ("eyex", "mem"): [
        (7.201007339433e-01, 1.817201133787e-01),
        (3.773352079268e-01, 2.618383797493e-01),
    ],
    ("eydx", "ame"): [
        (2.545581972418e-01, 6.106420147200e-02),
        (3.937058305522e-02, 2.714566023767e-02),
    ],
    ("eydx", "mem"): [
        (2.361295779368e-01, 5.958818211414e-02),
        (3.753272008164e-02, 2.604449944587e-02),
    ],
    ("dyex", "ame"): [
        (3.741855551708e-01, 8.457053992088e-02),
        (2.087059082029e-01, 1.401639800097e-01),
    ],
    ("dyex", "mem"): [
        (4.482524268215e-01, 9.638419724395e-02),
        (2.348857801494e-01, 1.611507177284e-01),
    ],
}
_COLUMN = {"eyex": "ey/ex", "eydx": "ey/dx", "dyex": "dy/ex"}


@pytest.mark.parametrize("slope, method", sorted(_ELASTICITY))
def test_margins_elasticities_match_stata(logit_fit, slope, method):
    d, m = logit_fit
    out = sp.margins(m, d, variables=["x", "z"], slope=slope, method=method)
    ref = np.array(_ELASTICITY[(slope, method)])
    # Stata differentiates numerically (~1e-8 relative)
    np.testing.assert_allclose(out[_COLUMN[slope]], ref[:, 0], rtol=1e-6)
    np.testing.assert_allclose(out["se"], ref[:, 1], rtol=1e-6)
    assert out.attrs["slope"] == slope


def test_margins_eyex_after_regress_matches_stata():
    d = _margins_data()
    fit = sp.regress("yl ~ x + z + C(g)", data=d)
    out = sp.margins(fit, d, variables=["x", "z"], slope="eyex")
    # Stata 18: regress yl x z i.g ; margins, eyex(x z)
    np.testing.assert_allclose(
        out["ey/ex"], [3.431853659300e-01, 4.225279066063e-01], rtol=1e-7
    )
    np.testing.assert_allclose(
        out["se"], [2.189360305533e-02, 4.426029699537e-02], rtol=1e-6
    )


def test_margins_elasticity_refuses_factor_and_skips_it_by_default(logit_fit):
    d, m = logit_fit
    with pytest.raises(MethodIncompatibility, match="factor"):
        sp.margins(m, d, variables=["g"], slope="eyex")
    assert sp.margins(m, d, slope="eyex")["variable"].tolist() == ["x", "z"]
    with pytest.raises(MethodIncompatibility):
        sp.margins(m, d, slope="elasticity")


# ---------------------------------------------------------------------------
# mitchell B6: list-valued at=
# ---------------------------------------------------------------------------


def test_margins_at_list_matches_stata():
    d = _quadratic()
    fit = sp.regress("y ~ age + I(age ** 2)", data=d)
    out = sp.margins(fit, d, variables=["age"], at={"age": [20, 30, 60]})
    # Stata 18: regress y c.age##c.age ; margins, dydx(age) at(age=(20 30 60))
    assert out["age"].tolist() == [20, 30, 60]
    np.testing.assert_allclose(
        out["dy/dx"],
        [3.376446655616e-01, 2.571958814820e-01, 1.584952924347e-02],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        out["se"],
        [2.014305321381e-02, 1.401466061988e-02, 8.060577556757e-03],
        rtol=1e-7,
    )


def test_margins_at_grid_elasticity_matches_stata(logit_fit):
    d, m = logit_fit
    out = sp.margins(
        m, d, variables=["x"], at={"x": [2, 4], "z": [9, 11]}, slope="eyex"
    )
    # Stata 18: margins, eyex(x) at(x=(2 4) z=(9 11)); z is also a result
    # column, so the at value is reported as at_z
    assert out["x"].tolist() == [2, 2, 4, 4]
    assert out["at_z"].tolist() == [9, 11, 9, 11]
    np.testing.assert_allclose(
        out["ey/ex"],
        [
            7.542853939498e-01,
            6.893824754652e-01,
            6.515320220511e-01,
            5.623434813016e-01,
        ],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        out["se"],
        [
            2.845000323384e-01,
            2.575986794524e-01,
            3.046682296495e-01,
            2.614970150785e-01,
        ],
        rtol=1e-6,
    )


def test_margins_scalar_at_unchanged(logit_fit):
    d, m = logit_fit
    a = sp.margins(m, d, variables=["x"], at={"z": 9})
    b = sp.margins(m, d, variables=["x"], at={"z": [9]})
    assert a.columns[0] == "variable" and b.columns[0] == "at_z"
    assert a["dy/dx"].iloc[0] == pytest.approx(b["dy/dx"].iloc[0], rel=1e-14)


# ---------------------------------------------------------------------------
# mitchell B7: nlcom with bare I(...) names
# ---------------------------------------------------------------------------


def test_nlcom_bare_transformed_names_match_stata():
    d = _quadratic()
    fit = sp.regress("y ~ age + I(age ** 2)", data=d)
    # Stata 18: regress y c.age##c.age ; nlcom -_b[age]/(2*_b[c.age#c.age])
    for expr in (
        "-age/(2*I(age ** 2))",
        "-age / (2 * I(age**2))",
        "-_b[age]/(2*_b[I(age ** 2)])",
    ):
        out = sp.nlcom(fit, expr)
        assert out["estimate"] == pytest.approx(6.197013906734e01, rel=1e-9)
        assert out["se"] == pytest.approx(1.128381936341e00, rel=1e-7)


def test_nlcom_unknown_name_still_refused():
    d = _quadratic()
    fit = sp.regress("y ~ age + I(age ** 2)", data=d)
    with pytest.raises(MethodIncompatibility):
        sp.nlcom(fit, "-age/(2*I(age ** 3))")


# ---------------------------------------------------------------------------
# mitchell B2: margins after sp.panel(method='re')
# ---------------------------------------------------------------------------


def test_margins_after_random_effects_match_stata():
    d = _panel()
    fit = sp.panel(d, "y ~ C(group) * t", entity="id", time="t", method="re")
    pm = sp.margins_at(fit, data=d, at={"group": [1, 2, 3]})
    # Stata 18: xtset id t ; xtreg y i.group##c.t, re ; margins group
    np.testing.assert_allclose(
        pm["margin"],
        [3.045114560000e02, 3.202618876923e02, 3.002628411765e02],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        pm["se"],
        [6.412552243181e-01, 5.624180369107e-01, 4.918203059675e-01],
        rtol=1e-6,
    )
    me = sp.margins(fit, data=d, variables=["t"], at={"group": [1, 2, 3]})
    # Stata 18: margins, dydx(t) at(group=(1 2 3))
    np.testing.assert_allclose(
        me["dy/dx"],
        [1.877583000000e00, 3.427407692308e00, 2.166027058823e00],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        me["se"],
        [2.894272942832e-01, 2.538445294574e-01, 2.219806015321e-01],
        rtol=1e-6,
    )


# ---------------------------------------------------------------------------
# islp 4: Tukey HSD in pwcompare
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "formula, ref",
    [
        # Stata 18: regress yl x z i.g ; pwcompare g, mcompare(tukey) effects
        (
            "yl ~ x + z + C(g)",
            [
                (
                    5.236554300262e-01,
                    1.637383920288e-01,
                    4.449282905438e-03,
                    1.375525640558e-01,
                    9.097582959966e-01,
                ),
                (
                    -4.046669969362e-01,
                    1.687097602788e-01,
                    4.517028760346e-02,
                    -8.024925841656e-01,
                    -6.841409706719e-03,
                ),
                (
                    -9.283224269623e-01,
                    1.574314501701e-01,
                    3.676325943669e-08,
                    -1.299553225991e00,
                    -5.570916279333e-01,
                ),
            ],
        ),
        # Stata 18: regress yl i.g ; pwcompare g, mcompare(tukey) effects
        # (unequal group sizes: Tukey-Kramer)
        (
            "yl ~ C(g)",
            [
                (
                    5.903420760234e-01,
                    2.451201749745e-01,
                    4.405281166290e-02,
                    1.236573940669e-02,
                    1.168318412640e00,
                ),
                (
                    -4.064654953146e-01,
                    2.526442555116e-01,
                    2.437945288145e-01,
                    -1.002183090910e00,
                    1.892521002811e-01,
                ),
                (
                    -9.968075713380e-01,
                    2.356991550145e-01,
                    9.777440115522e-05,
                    -1.552569797655e00,
                    -4.410453450215e-01,
                ),
            ],
        ),
    ],
)
def test_pwcompare_tukey_matches_stata(formula, ref):
    d = _margins_data()
    fit = sp.regress(formula, data=d)
    out = sp.pwcompare(fit, d, "g", adjust="tukey")
    ref = np.array(ref)
    np.testing.assert_allclose(out["diff"], ref[:, 0], rtol=1e-9)
    np.testing.assert_allclose(out["se"], ref[:, 1], rtol=1e-8)
    # studentized-range tails are numerical integrals: Stata, R ptukey and
    # scipy agree to ~1e-6 relative, and only to ~1e-10 absolute far out
    # (3.676e-8 / 3.634e-8 / 3.666e-8 for the last row)
    np.testing.assert_allclose(out["pvalue_adj"], ref[:, 2], rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(out["ci_lower"], ref[:, 3], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(out["ci_upper"], ref[:, 4], rtol=1e-6, atol=1e-8)


def test_pwcompare_tukey_two_levels_is_unadjusted_t():
    d = _margins_data()
    d = d[d.g < 3]
    fit = sp.regress("yl ~ x + C(g)", data=d)
    out = sp.pwcompare(fit, d, "g", adjust="tukey")
    # identity: with two groups Q(2, df) / sqrt(2) is |t(df)|
    assert out["pvalue_adj"].iloc[0] == pytest.approx(out["pvalue"].iloc[0], rel=1e-6)


# ---------------------------------------------------------------------------
# baum C9: df1 / df2 in sp.test
# ---------------------------------------------------------------------------


def test_test_reports_df1_df2_alongside_df():
    d = _margins_data()
    fit = sp.regress("yl ~ x + z", data=d)
    out = sp.test(fit, "x = z = 0")
    assert out["df"] == (2, 247)
    assert (out["df1"], out["df2"]) == out["df"]
    # identity: the p-value is that of F(df1, df2)
    assert out["pvalue"] == pytest.approx(
        stats.f.sf(out["statistic"], out["df1"], out["df2"]), rel=1e-12
    )
    lg = sp.logit("yb ~ x + z", data=d)
    chi = sp.test(lg, "x = z = 0")
    assert chi["df1"] == 2 and chi["df2"] is None


# ---------------------------------------------------------------------------
# mitchell B1: covariance lookup order
# ---------------------------------------------------------------------------


class _WithMethod:
    def __init__(self, V, names):
        self.params = pd.Series([1.0, 2.0], index=names)
        self.std_errors = pd.Series(np.sqrt(np.diag(V)), index=names)
        self._V = pd.DataFrame(V, index=names, columns=names)

    def vcov(self):
        return self._V.iloc[::-1, ::-1]  # labelled, in another order


def test_covariance_found_through_vcov_method():
    V = np.array([[0.04, 0.01], [0.01, 0.09]])
    res = _WithMethod(V, ["a", "b"])
    found, _ = coefficient_covariance(res)
    np.testing.assert_array_equal(found, V)
    # lincom of two coefficients now uses the off-diagonal term
    out = sp.lincom(res, "a + b")
    assert out["se"] == pytest.approx(np.sqrt(0.04 + 0.09 + 2 * 0.01), rel=1e-12)


def test_covariance_from_model_info_and_failing_method():
    class _Res:
        params = pd.Series([1.0, 2.0], index=["a", "b"])
        std_errors = pd.Series([0.2, 0.3], index=["a", "b"])
        model_info = {"var_cov": np.array([[0.04, -0.02], [-0.02, 0.09]])}
        data_info: dict = {}

        def vcov(self):
            raise MethodIncompatibility("no matrix")

    found, _ = coefficient_covariance(_Res())
    assert found[0, 1] == pytest.approx(-0.02)


def test_covariance_not_matching_se_is_ignored():
    class _Res:
        params = pd.Series([1.0, 2.0], index=["a", "b"])
        std_errors = pd.Series([0.5, 0.3], index=["a", "b"])
        data_info = {"var_cov": np.array([[0.04, 0.0], [0.0, 0.09]])}

    found, _ = coefficient_covariance(_Res())
    assert found is None


# ---------------------------------------------------------------------------
# intreg: rows open at both ends are outside the margins sample
# ---------------------------------------------------------------------------


def test_intreg_margins_drop_rows_open_at_both_ends():
    rng = np.random.default_rng(3)
    n = 200
    x = rng.normal(size=n).round(4)
    ys = 1 + 0.5 * x + rng.normal(size=n)
    lo = np.floor(ys)
    hi = lo + 1
    lo[:20] = -np.inf
    hi[20:35] = np.inf
    lo[35], hi[35] = -np.inf, np.inf
    d = pd.DataFrame({"lo": lo, "hi": hi, "x": x})
    fit = sp.intreg(d, y_lower="lo", y_upper="hi", x=["x"])
    out = sp.margins(fit, d, predict="pr(0,2)")
    # Stata 18 (infinite bounds written as missing): intreg lo hi x ;
    # margins, dydx(x) predict(pr(0,2)) -> r(N) = 199
    assert out.attrs["n"] == 199
    keep = np.isfinite(d[["lo", "hi"]].to_numpy()).any(axis=1)
    b0, b1 = fit.params.iloc[0], fit.params.iloc[1]
    s = fit.params.iloc[2]
    xb = b0 + b1 * x[keep]
    # closed form: d Pr(0 < y* < 2) / dx = -(b/s) [phi((2-xb)/s) - phi(-xb/s)]
    exact = np.mean(
        -(b1 / s) * (stats.norm.pdf((2 - xb) / s) - stats.norm.pdf(-xb / s))
    )
    assert out["dy/dx"].iloc[0] == pytest.approx(exact, rel=1e-8)


def test_binary_on_one_arm_without_source_warns():
    d = _treatment_data()
    fit = sp.logit("y ~ d + x + z", data=d)
    from statspai.postestimation import marginaleffects as me_mod

    model = me_mod._Model(fit, d[d.d == 1], "avg_comparisons")
    model._source = None
    del fit.data_info["X"]  # the stored design would still show both values
    with pytest.warns(StatsPAIWarning, match="single value"):
        assert me_mod._variable_kind(model, "d") == "numeric"


# ---------------------------------------------------------------------------
# a variable entered both as a factor and numerically
# ---------------------------------------------------------------------------


def _ambiguous_fit():
    rng = np.random.default_rng(1)
    n = 300
    d = pd.DataFrame({"z": rng.normal(size=n), "c": rng.integers(1, 4, n)})
    d["y"] = d.z + 0.5 * (d.c == 3) + 0.2 * (d.c == 2) + rng.normal(size=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # I(c == 3) is collinear with C(c)
        return d, sp.regress("y ~ z + I(c == 3) + C(c)", data=d)


def test_margins_names_the_ambiguity():
    d, fit = _ambiguous_fit()
    with pytest.raises(MethodIncompatibility, match="both as a factor"):
        sp.margins(fit, d, variables=["c"])
    with pytest.warns(StatsPAIWarning, match="both as a factor"):
        out = sp.margins(fit, d)
    assert out["variable"].tolist() == ["z"]


def test_margins_at_with_ambiguous_variable_equals_factor_only_model():
    d, fit = _ambiguous_fit()
    plain = sp.regress("y ~ z + C(c)", data=d)
    # identity: I(c == 3) adds nothing to C(c), so the fits and their
    # predictive margins coincide; setting c is defined for both readings
    a = sp.margins_at(fit, d, at={"c": [1, 2, 3]})
    b = sp.margins_at(plain, d, at={"c": [1, 2, 3]})
    np.testing.assert_allclose(a["margin"], b["margin"], rtol=1e-10)
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-8)
