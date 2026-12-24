"""sp.npregress, sp.npdensity and sp.npcdensity against R np 0.70-5 and
Stata 18 ``npregress kernel`` on the same bytes.

Fixtures: ``_generate_np_kernel.R`` (writes the data too) and
``_generate_np_kernel_Stata.do``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.nonparametric._np_density_core import (
    ConditionalCriterion,
    joint_criterion,
)

FIX = Path(__file__).parent / "_fixtures"
X = ["a", "b", "u", "o"]
H = [0.6, 0.9, 0.25, 0.35]
H_WIDE = [1.2, 1.5, 0.25, 0.35]
#: np's default kernels of categorical variables
NP = {"unordered_kernel": "aitchison-aitken", "ordered_kernel": "li-racine"}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "np_kernel_data.csv")


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "np_kernel_np.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def stata():
    s = pd.read_csv(FIX / "np_kernel_stata.csv", skipinitialspace=True)
    return {k: g["value"].to_numpy() for k, g in s.groupby("case", sort=False)}


def reg(data, x=X, **kw):
    types = {"unordered": "u", "ordered": [v for v in x if v in ("o", "g")]}
    opts = {**types, **NP, "bandwidth": H, "vce": "none", **kw}
    return sp.npregress(data, "y", x, **opts)


# ---- R np: regression ------------------------------------------------------
@pytest.mark.parametrize(
    "case, options",
    [
        ("lc", {"degree": 0}),
        ("ll", {}),
        ("ll_epan", {"kernel": "epan", "bandwidth": H_WIDE}),
        ("lc_gauss4", {"degree": 0, "order": 4}),
        (
            "lc_epan4",
            {"degree": 0, "kernel": "epan", "order": 4, "bandwidth": H_WIDE},
        ),
        (
            "lc_uniform",
            {"degree": 0, "kernel": "uniform", "bandwidth": [1.1, 1.6, 0.25, 0.35]},
        ),
        ("ll_aa_wvr", {"ordered_kernel": "wang-van-ryzin"}),
        ("ll_rly", {"ordered_kernel": "racine-li-yan"}),
    ],
)
def test_fit_and_derivatives_equal_npreg(data, ref, case, options):
    fit, want = reg(data, **options), ref["reg"][case]
    np.testing.assert_allclose(fit.fitted[:12], want["fit"], rtol=1e-11)
    assert fit.r_squared == pytest.approx(want["r2"], rel=1e-12)
    # np writes the constant of its 4th-order Epanechnikov kernel with ten
    # digits, which shows in the derivatives
    tol, atol = (1e-7, 2e-8) if case == "lc_epan4" else (1e-9, 1e-12)
    grad = np.array(want["grad"])[:, :2]
    np.testing.assert_allclose(fit.gradients.iloc[:12, :2], grad, rtol=tol, atol=atol)


def test_contrasts_equal_npreg(data, ref):
    """np differences an ordered variable from the category below and an
    unordered one from the base category."""
    grad = np.array(ref["reg"]["lc"]["grad"])
    fit = reg(data, degree=0)
    u, o = data["u"][:12], data["o"][:12]
    mine = np.where(u == "q", fit.gradients["u[q vs p]"][:12], 0.0)
    mine = np.where(u == "r", fit.gradients["u[r vs p]"][:12], mine)
    np.testing.assert_allclose(mine, grad[:, 2], atol=1e-12)
    row = int(np.flatnonzero(o == 4)[0])
    step = fit.gradients["o[4 vs 1]"] - fit.gradients["o[3 vs 1]"]
    assert step[row] == pytest.approx(grad[row, 3], rel=1e-10)


def test_quadratic_gaps_and_discrete_only_equal_npreg(data, ref):
    fit = reg(data, degree=2)
    np.testing.assert_allclose(fit.fitted[:12], ref["reg"]["lp2"]["fit"], rtol=1e-11)
    # ordered values 1, 2, 5, 7: distances are those of the values
    fit = reg(data, ["a", "b", "u", "g"])
    want = ref["reg"]["ll_gap"]["fit"]
    np.testing.assert_allclose(fit.fitted[:12], want, rtol=1e-11)
    fit = reg(data, ["u", "o"], bandwidth=[0.25, 0.35], degree=0)
    want = ref["reg"]["discrete"]["fit"]
    np.testing.assert_allclose(fit.fitted[:12], want, rtol=1e-12)


@pytest.mark.parametrize("case", ["lc cv.ls", "lc cv.aic", "ll cv.ls", "ll cv.aic"])
def test_bandwidth_criteria_equal_npregbw(data, ref, case):
    """The criterion at np's bandwidths is np's, and our minimum is not above
    it. (Bandwidths agree to the tolerance of np's search, 1e-4.)"""
    kind, method = case.split()
    rule = "cv" if method == "cv.ls" else "aicc"
    want = ref["reg_select"][case]
    fit = reg(data, degree=0 if kind == "lc" else 1, bandwidth=rule)
    at = fit._lp.criterion(np.array(want["bw"]), rule, False)[0]
    assert at == pytest.approx(want["fval"], rel=1e-12)
    # 1e-8: our largest bandwidth is 1e4 standard deviations, np's 4e6
    assert fit.criterion <= want["fval"] + 1e-8
    finite = np.array(want["bw"]) < 100
    np.testing.assert_allclose(
        fit.bandwidths[finite], np.array(want["bw"])[finite], rtol=1e-3
    )


# ---- R np: densities -------------------------------------------------------
@pytest.mark.parametrize(
    "case, options",
    [
        ("np_default", {}),
        ("rly", {"ordered_kernel": "racine-li-yan"}),
        (
            "lr_wvr",
            {"unordered_kernel": "li-racine", "ordered_kernel": "wang-van-ryzin"},
        ),
        ("epan", {"kernel": "epan"}),
        ("gauss4", {"order": 4}),
        ("gauss6", {"order": 6}),
        ("epan8", {"kernel": "epan", "order": 8, "bandwidth": [1.8, 2.7, 0.25, 0.35]}),
        ("uniform", {"kernel": "uniform"}),
    ],
)
def test_joint_density_equals_npudens(data, ref, case, options):
    opts = {"unordered": "u", "ordered": "o", "bandwidth": H, **NP, **options}
    fit = sp.npdensity(data, X, **opts)
    np.testing.assert_allclose(fit.density[:12], ref["den"][case], rtol=1e-11)


@pytest.mark.parametrize("rule, sign", [("cv_ml", -150.0), ("cv_ls", -1.0)])
def test_joint_criteria_equal_npudensbw(data, ref, rule, sign):
    want = ref["den_select"][rule.replace("_", ".") + " liracine"]
    fit = sp.npdensity(data, X, unordered="u", ordered="o", bandwidth=rule, **NP)
    f = joint_criterion(fit._dk, fit._mixed.xc, fit._mixed.codes, rule)
    # np's kernel sums over the integers are truncated at 1e-10 for cv.ls
    at = f(np.array(want["bw"]), False)[0] * sign
    assert at == pytest.approx(want["fval"], rel=2e-9)
    assert fit.criterion * sign >= want["fval"] - 1e-9  # np maximises


def test_joint_distribution_equals_npudist(data, ref):
    fit = sp.npdensity(data, ["a", "b", "o"], ordered="o", bandwidth=[0.6, 0.9, 0.35])
    # np approximates the normal distribution function to about 1e-10
    np.testing.assert_allclose(fit.cdf()[:12], ref["cdf"], rtol=1e-9)


@pytest.mark.parametrize(
    "case, options",
    [
        ("np_default", {}),
        ("rly", {"ordered_kernel": "racine-li-yan"}),
        ("epan", {"kernel": "epan", "bandwidth": [0.8, 1.0, 0.25, 0.35]}),
    ],
)
def test_conditional_density_equals_npcdens(data, ref, case, options):
    opts = {"unordered": "u", "ordered": "o", "bandwidth": [0.4, 0.5, 0.25, 0.35]}
    fit = sp.npcdensity(data, "y", ["a", "u", "o"], **{**opts, **NP, **options})
    np.testing.assert_allclose(fit.density[:12], ref["cden"][case], rtol=1e-11)


def test_categorical_response_equals_npcdens(data, ref):
    fit = sp.npcdensity(data, "u", ["a", "y"], unordered="u", bandwidth=[0.2, 0.5, 0.6])
    want = ref["cden"]["categorical_y"]
    np.testing.assert_allclose(fit.density[:12], want, rtol=1e-11)
    p = fit.probabilities()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-12)


def test_conditional_criteria_equal_npcdensbw(data, ref):
    opts = {"unordered": "u", "ordered": "o", **NP}
    fit = sp.npcdensity(data, "y", ["a", "u", "o"], bandwidth="cv_ml", **opts)
    args = (fit._ky, fit._kx, fit._mixed.xc, fit._mixed.codes)
    want = ref["cden_select"]["cv.ml"]
    at = -150.0 * ConditionalCriterion(*args, "cv_ml")(np.array(want["bw"]), False)[0]
    assert at == pytest.approx(want["fval"], rel=1e-12)
    assert -150.0 * fit.criterion >= want["fval"] - 1e-9
    # np keeps observation i in the squared term; the published criterion
    # (our default) leaves it out, and is then a different number
    want = ref["cden_select"]["cv.ls"]
    bw = np.array(want["bw"])
    as_np = ConditionalCriterion(*args, "cv_ls", square_loo=False)(bw, False)[0]
    assert -as_np == pytest.approx(want["fval"], rel=2e-9)
    ours = ConditionalCriterion(*args, "cv_ls")(bw, False)[0]
    assert abs(ours - as_np) > 1e-3


def test_conditional_distribution_equals_npcdist(data, ref):
    want = ref["cden_select"]["cdf"]
    opts = {"unordered": "u"}
    fit = sp.npcdensity(data, "y", ["a", "u"], bandwidth="cv_cdf", **opts)
    assert fit.criterion <= want["fval"] + 1e-10
    np.testing.assert_allclose(fit.bandwidths, want["bw"], rtol=1e-3)
    fit = sp.npcdensity(data, "y", ["a", "u"], bandwidth=want["bw"], **opts)
    np.testing.assert_allclose(fit.cdf()[:12], want["fit"], rtol=1e-9)
    # npqreg stops its search at about 1e-4; ours is the exact inverse
    q = fit.quantile(q=0.3)
    np.testing.assert_allclose(q[:12], want["q30"], atol=5e-4)
    at = fit.cdf(data[["a", "u"]].assign(y=q))
    np.testing.assert_allclose(at, 0.3, atol=1e-12)


# ---- Stata npregress kernel ------------------------------------------------
@pytest.mark.parametrize(
    "case, kernel", [("epanechnikov", "epan"), ("gaussian", "gaussian")]
)
def test_equals_stata_npregress_kernel(data, stata, case, kernel):
    fit = sp.npregress(
        data,
        "y",
        ["a", "b", "u"],
        kernel=kernel,
        discrete_terms="linear",
        bandwidth=[0.9, 1.5, 0.2],
        gradient_bandwidth=[1.1, 1.9],
    )
    np.testing.assert_allclose(fit.params, stata[case][:5], rtol=1e-12)
    assert fit.r_squared == pytest.approx(stata[case][5], rel=1e-12)
    np.testing.assert_allclose(fit.fitted[:8], stata[f"{case}_fit"], rtol=1e-12)
    np.testing.assert_allclose(fit.gradients["a"][:8], stata[f"{case}_da"], rtol=1e-11)
    np.testing.assert_allclose(fit.gradients["b"][:8], stata[f"{case}_db"], rtol=1e-11)
    if kernel == "gaussian":
        m = fit.margins({"a": [-1, 0, 1]})
        np.testing.assert_allclose(m["margin"], stata["margins"], rtol=1e-12)
        # analytic standard errors against Stata's 1,000 bootstrap draws,
        # whose own simulation error is 2 to 3%
        np.testing.assert_allclose(fit.std_errors, stata["gaussian_bse"], rtol=0.08)
        np.testing.assert_allclose(m["se"], stata["margins_bse"], rtol=0.08)


def test_bandwidths_equal_stata(data, stata):
    """Stata with tolerance(1e-12), continuous regressors only."""
    fit = sp.npregress(data, "y", ["a", "b"], vce="none")
    # flat optimum: Stata's line search leaves about 3e-6
    np.testing.assert_allclose(fit.bandwidths, stata["cv"], rtol=2e-5)
