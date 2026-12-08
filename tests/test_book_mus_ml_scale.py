"""Scale sensitivity of the likelihood estimators.

Found replicating Cameron and Trivedi, *Microeconometrics Using Stata*
(2nd ed.), against Stata 18 MP:

* ``sp.ivprobit``: standard errors up to 28% off when a regressor (age
  squared) is on a much larger scale than its coefficient, because the
  finite-difference step of the Hessian was tied to ``max(1, |theta|)``.
* ``sp.truncreg`` / ``sp.xttobit``: no convergence (and wrong coefficients
  returned without a clear warning) when the outcome is in dollars.

The data are synthetic, generated here from a fixed seed. The Stata
numbers come from the same rows written to CSV with 17 significant digits
and read with ``import delimited ..., asdouble`` (Stata 18 MP); the command
that produced each block is quoted next to it.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.exceptions import ConvergenceWarning
from statspai.regression._optim_helpers import (
    LocationScaleStandardiser,
    ml_fit,
    ml_scores_hessian,
)

XS = ["age", "age2", "female"]


def _make_data() -> pd.DataFrame:
    rng = np.random.default_rng(20261202)
    n_id, t = 200, 4
    n = n_id * t
    pid = np.repeat(np.arange(1, n_id + 1), t)
    age = np.round(rng.uniform(25, 75, n), 1)
    female = (rng.uniform(size=n) < 0.5).astype(float)
    z1 = rng.normal(size=n)
    z2 = (rng.uniform(size=n) < 0.4).astype(float)
    a = (age - 50.0) / 10.0
    u_i = np.repeat(rng.normal(size=n_id), t)
    e = rng.normal(size=n)
    v = rng.normal(size=n)
    # spending in dollars, censored at 0 for 37% of the rows
    spend = 1000.0 * (0.8 + 0.5 * a - 0.25 * a * a + 0.4 * female + 0.7 * u_i + 1.2 * e)
    # a continuous endogenous regressor and a binary outcome
    linc = 10.0 + 0.3 * a + 0.5 * z1 + 0.4 * z2 + 0.7 * v
    u = 0.5 * v + np.sqrt(0.75) * rng.normal(size=n)
    ins = (-0.2 + 0.6 * (linc - 10.0) + 0.4 * a - 0.2 * a * a + 0.3 * female + u) > 0
    return pd.DataFrame(
        {
            "id": pid,
            "age": age,
            "age2": age * age,
            "female": female,
            "z1": z1,
            "z2": z2,
            "med": np.round(np.maximum(spend, 0.0), 2),
            "linc": np.round(linc, 6),
            "ins": ins.astype(float),
        }
    )


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    d = _make_data()
    # guards the hard-coded Stata numbers against a change in the generator
    assert len(d) == 800
    assert int((d["med"] == 0).sum()) == 296
    assert d["med"].sum() == pytest.approx(697010.56, abs=1e-6)
    assert d["ins"].sum() == 316
    return d


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# The numerical Hessian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e3, 1e6])
def test_hessian_matches_closed_form_at_any_regressor_scale(scale):
    """Probit has a closed-form Hessian, ``-X' diag(lam (xb + lam)) X``.

    The numerical one must reproduce the standard errors it implies however
    the regressors are scaled. The design has age and age squared, whose
    near-collinearity amplifies any error in the Hessian (the tolerance,
    2e-8, is about 100 times what is observed, 1e-10 to 7e-10; the previous
    step rule gave 5e-4 at scale 1 and negative variances at 1e3).
    """
    rng = np.random.default_rng(1)
    n = 3000
    age = rng.uniform(50, 90, n)
    w = rng.normal(size=n)
    a = (age - 70) / 10
    y = (0.2 + 0.5 * a - 0.3 * a * a + 0.4 * w + rng.normal(size=n) > 0) * 1.0
    q = 2.0 * y - 1.0
    X = np.column_stack([np.ones(n), age, age * age * scale, w * 1e4])

    def obs(theta):
        return special.log_ndtr(q * (X @ theta))

    # closed-form Newton to the probit maximum
    Xc = np.column_stack([np.ones(n), a, a * a, w])
    # Xc = X M, written out: a = (age - 70) / 10 and
    # a^2 = (age^2 - 140 age + 4900) / 100
    M = np.array(
        [
            [1.0, -7.0, 49.0, 0.0],
            [0.0, 0.1, -1.4, 0.0],
            [0.0, 0.0, 0.01 / scale, 0.0],
            [0.0, 0.0, 0.0, 1e-4],
        ]
    )
    b = np.zeros(4)
    for _ in range(50):
        xb = Xc @ b
        lam = q * np.exp(stats.norm.logpdf(q * xb) - special.log_ndtr(q * xb))
        info = (Xc * (lam * (xb + lam))[:, None]).T @ Xc
        step = np.linalg.solve(info, Xc.T @ lam)
        b = b + step
        if np.max(np.abs(step)) < 1e-13:
            break
    theta = M @ b
    xb = Xc @ b
    lam = q * np.exp(stats.norm.logpdf(q * xb) - special.log_ndtr(q * xb))
    info_c = (Xc * (lam * (xb + lam))[:, None]).T @ Xc
    se_exact = np.sqrt(np.diag(M @ np.linalg.inv(info_c) @ M.T))

    scores, H = ml_scores_hessian(obs, theta)
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    np.testing.assert_allclose(se, se_exact, rtol=2e-8)
    assert scores.shape == (n, 4)


def test_hessian_single_difference_is_close_to_extrapolated():
    rng = np.random.default_rng(3)
    n = 500
    X = np.column_stack([np.ones(n), rng.normal(size=n) * 1e5])
    y = (rng.uniform(size=n) < 0.4) * 1.0
    q = 2.0 * y - 1.0

    def obs(theta):
        return special.log_ndtr(q * (X @ theta))

    theta = np.array([-0.25, 1e-6])
    _, H = ml_scores_hessian(obs, theta)
    _, H1 = ml_scores_hessian(obs, theta, extrapolate=False)
    xb = X @ theta
    lam = q * np.exp(stats.norm.logpdf(q * xb) - special.log_ndtr(q * xb))
    exact = -(X * (lam * (xb + lam))[:, None]).T @ X
    scale = np.sqrt(np.outer(np.diag(exact), np.diag(exact)))
    assert np.max(np.abs(H - exact) / scale) < 1e-10
    assert np.max(np.abs(H1 - exact) / scale) < 1e-7


# ---------------------------------------------------------------------------
# ivprobit (A3)
# ---------------------------------------------------------------------------

# ivprobit ins age age2 female (linc = z1 z2)            [e(b), sqrt(diag(e(V)))]
IVP_NAMES = [
    "ins:linc",
    "ins:age",
    "ins:age2",
    "ins:female",
    "ins:Intercept",
    "linc:age",
    "linc:age2",
    "linc:female",
    "linc:z1",
    "linc:z2",
    "linc:Intercept",
    "/athrho2_1",
    "/lnsigma2",
]
IVP_B = [
    0.67080551216413,
    0.26495330059995,
    -0.0023202490159245,
    0.455435240946,
    -14.465834029949,
    0.043277950421444,
    -0.00016751270145346,
    -0.03555821216962,
    0.49357212248053,
    0.43100328884137,
    8.244675438504,
    0.66059147839159,
    -0.29988323877531,
]
IVP_SE = [
    0.13545178799296,
    0.03575640640508,
    0.00034432278022192,
    0.11162248833458,
    1.8696331073274,
    0.014547901688928,
    0.0001445646308738,
    0.052579312524239,
    0.026137174163303,
    0.050010786660095,
    0.34637769905517,
    0.097090033306478,
    0.025000068072084,
]
IVP_LL = -1182.53998130869
# ivprobit ins age age2 female (linc = z1 z2), vce(robust)
IVP_SE_ROBUST = [
    0.13445822517619,
    0.032990455147617,
    0.00032250138519086,
    0.11014791133607,
    1.7755416402323,
    0.013953805102132,
    0.00013603661644939,
    0.052353240459933,
    0.02596110716309,
    0.049734984660046,
    0.33785602113396,
    0.094601540953592,
    0.025074199359378,
]
# ivprobit ins age age2 female (linc = z1 z2), vce(cluster id)
IVP_SE_CLUSTER = [
    0.13224452907294,
    0.033657885982751,
    0.00032543399740329,
    0.10591343017206,
    1.6764313880487,
    0.015170838636072,
    0.00014934074678667,
    0.052404832519061,
    0.025855516134078,
    0.048685721233315,
    0.36014271906752,
    0.089841319182717,
    0.026155099426493,
]


@pytest.mark.parametrize(
    "kwargs, se_stata",
    [
        ({}, IVP_SE),
        ({"vce": "robust"}, IVP_SE_ROBUST),
        ({"cluster": "id"}, IVP_SE_CLUSTER),
    ],
    ids=["oim", "robust", "cluster"],
)
def test_ivprobit_matches_stata_with_age_squared(data, kwargs, se_stata):
    """Stata 18 ``ivprobit`` with raw age and age squared, to 1e-6.

    Observed: coefficients 3e-9, standard errors 3e-8. Before the fix the
    OIM standard error of ``ins:linc`` on this design was off by more than
    the tolerance by orders of magnitude (28% on the book's HRS extract).
    """
    r = sp.ivprobit(data, "ins", x=XS, endog="linc", instruments=["z1", "z2"], **kwargs)
    np.testing.assert_allclose(r.params[IVP_NAMES], IVP_B, rtol=1e-6)
    np.testing.assert_allclose(r.std_errors[IVP_NAMES], se_stata, rtol=1e-6)
    assert r.model_info["log_likelihood"] == pytest.approx(IVP_LL, abs=1e-8)


def test_ivprobit_standard_errors_do_not_depend_on_regressor_units(data):
    """Rescaling a regressor rescales its coefficient and nothing else."""
    base = sp.ivprobit(data, "ins", x=XS, endog="linc", instruments=["z1", "z2"])
    alt = data.assign(age2=data["age2"] / 1000.0, z1=data["z1"] * 1e4)
    res = sp.ivprobit(alt, "ins", x=XS, endog="linc", instruments=["z1", "z2"])
    factor = pd.Series(1.0, index=base.params.index)
    factor["ins:age2"] = factor["linc:age2"] = 1000.0
    factor["linc:z1"] = 1e-4
    np.testing.assert_allclose(res.params, base.params * factor, rtol=1e-7)
    np.testing.assert_allclose(res.std_errors, base.std_errors * factor, rtol=1e-7)


# ---------------------------------------------------------------------------
# truncreg (A4)
# ---------------------------------------------------------------------------

# gen double a = (age - 50)/10
# gen double a2 = a*a
# truncreg med a a2 female, ll(0)
# Stata stops about 1.5e-6 short of the maximum on this likelihood (its own
# tightened run, nrtolerance(1e-13), reports "convergence not achieved"); at
# its point the closed-form score of ln sigma is -2e-7, at ours 1e-16
# (test_truncreg_is_at_the_maximum below). Hence 1e-5 here, not 1e-6.
TRUNC_STATA = {
    "a": (567.69570146655, 109.09894348303),
    "a2": (-313.70675224036, 72.141229300337),
    "female": (391.74073264616, 184.2887205803),
    "Intercept": (675.43313771448, 223.80602320355),
}
TRUNC_SIGMA = (1380.9604151936, 95.410069695065)
TRUNC_LL = -4091.59286398433
# truncreg med a a2 female, ll(0) vce(robust)
TRUNC_SE_ROBUST = {
    "a": 107.41506386151,
    "a2": 69.879056455339,
    "female": 187.94875555836,
    "Intercept": 245.10146617663,
}


def _centred(d: pd.DataFrame) -> pd.DataFrame:
    a = (d["age"] - 50.0) / 10.0
    return d.assign(a=a, a2=a * a)


def test_truncreg_dollars_matches_stata(data):
    d = _centred(data)
    r = _quiet(sp.truncreg, d, y="med", x=["a", "a2", "female"], ll=0)
    assert r.model_info["converged"] is True
    assert r.model_info["n_truncated"] == 296
    for name, (b, se) in TRUNC_STATA.items():
        assert r.params[name] == pytest.approx(b, rel=1e-5)
        assert r.std_errors[name] == pytest.approx(se, rel=1e-5)
    assert r.model_info["sigma"] == pytest.approx(TRUNC_SIGMA[0], rel=1e-5)
    # delta method: se(sigma) = sigma * se(ln sigma)
    assert r.model_info["sigma"] * r.std_errors["ln_sigma"] == pytest.approx(
        TRUNC_SIGMA[1], rel=1e-5
    )
    assert r.diagnostics["log_likelihood"] == pytest.approx(TRUNC_LL, abs=1e-8)
    rob = _quiet(
        sp.truncreg, d, y="med", x=["a", "a2", "female"], ll=0, robust="robust"
    )
    for name, se in TRUNC_SE_ROBUST.items():
        assert rob.std_errors[name] == pytest.approx(se, rel=1e-5)


def test_truncreg_is_at_the_maximum(data):
    """The closed-form score of the truncated-normal likelihood is zero at
    the reported estimate, with raw age and age squared as regressors."""
    r = _quiet(sp.truncreg, data, y="med", x=XS, ll=0)
    d = data[data["med"] > 0]
    X = np.column_stack([np.ones(len(d)), d[XS].to_numpy()])
    y = d["med"].to_numpy()
    b = r.params[["Intercept"] + XS].to_numpy()
    sigma = r.model_info["sigma"]
    xb = X @ b
    z, c = (y - xb) / sigma, xb / sigma
    lam = np.exp(stats.norm.logpdf(c) - special.log_ndtr(c))
    score_b = X.T @ ((z - lam) / sigma)
    score_lns = np.sum(-1.0 + z * z + lam * c)
    # in units of the standard errors: the Newton step these scores imply
    V = np.asarray(r.data_info["var_cov"])
    step = V @ np.r_[score_b, score_lns]
    assert np.max(np.abs(step) / r.std_errors.to_numpy()) < 1e-9


@pytest.mark.parametrize("vce", ["nonrobust", "robust"])
def test_truncreg_is_scale_equivariant(data, vce):
    """y and the limit times 1000: slopes and their standard errors times
    1000, ln sigma up by ln 1000 with the same standard error, the
    log-likelihood down by n ln 1000."""
    d = data.assign(med_k=data["med"] / 1000.0, female=data["female"] * 250.0)
    big = _quiet(sp.truncreg, d, y="med", x=XS, ll=0, robust=vce)
    small = _quiet(sp.truncreg, d, y="med_k", x=XS, ll=0, robust=vce)
    slopes = ["Intercept"] + XS
    np.testing.assert_allclose(
        big.params[slopes], 1000.0 * small.params[slopes], rtol=1e-8
    )
    np.testing.assert_allclose(
        big.std_errors[slopes], 1000.0 * small.std_errors[slopes], rtol=1e-8
    )
    assert big.params["ln_sigma"] == pytest.approx(
        small.params["ln_sigma"] + np.log(1000.0), abs=1e-9
    )
    assert big.std_errors["ln_sigma"] == pytest.approx(
        small.std_errors["ln_sigma"], rel=1e-8
    )
    n = big.data_info["n_obs"]
    assert big.diagnostics["log_likelihood"] == pytest.approx(
        small.diagnostics["log_likelihood"] - n * np.log(1000.0), abs=1e-7
    )


def test_truncreg_two_sided_and_upper_limits_are_scale_equivariant(data):
    d = data.assign(med_k=data["med"] / 1000.0)
    for lims in ({"ll": 0, "ul": 4000.0}, {"ul": 3000.0}):
        small_lims = {k: v / 1000.0 for k, v in lims.items()}
        big = _quiet(sp.truncreg, d, y="med", x=XS, **lims)
        small = _quiet(sp.truncreg, d, y="med_k", x=XS, **small_lims)
        assert big.model_info["converged"] and small.model_info["converged"]
        slopes = ["Intercept"] + XS
        np.testing.assert_allclose(
            big.params[slopes], 1000.0 * small.params[slopes], rtol=1e-7
        )
        np.testing.assert_allclose(
            big.std_errors[slopes], 1000.0 * small.std_errors[slopes], rtol=1e-7
        )


# ---------------------------------------------------------------------------
# tobit / intreg
# ---------------------------------------------------------------------------

# tobit med age age2 female, ll(0)        (Stata reports var(e.med))
# gen double lo = med if med > 0
# gen double hi = med
# intreg lo hi age age2 female            (reports lnsigma)
TOBIT_STATA = {
    "Intercept": (-7198.6914865119, 765.42229337618),
    "age": (267.55915241433, 30.80493674097),
    "age2": (-2.1785635707397, 0.29760185937843),
    "female": (337.41676243711, 100.74776212898),
}
TOBIT_LNSIGMA = (7.1745438108263, 0.033538509245032)
TOBIT_LL = -4532.56135485204


def test_tobit_dollars_matches_stata(data):
    r = sp.tobit(data, y="med", x=XS, ll=0)
    det = r.detail.set_index("variable")
    for name, (b, se) in TOBIT_STATA.items():
        assert det.loc[name, "coefficient"] == pytest.approx(b, rel=1e-8)
        assert det.loc[name, "se"] == pytest.approx(se, rel=1e-8)
    sigma = np.exp(TOBIT_LNSIGMA[0])
    assert det.loc["sigma", "coefficient"] == pytest.approx(sigma, rel=1e-8)
    assert det.loc["sigma", "se"] == pytest.approx(sigma * TOBIT_LNSIGMA[1], rel=1e-8)
    assert r.model_info["log_likelihood"] == pytest.approx(TOBIT_LL, abs=1e-8)
    assert r.model_info["converged"] is True
    # the per-observation contributions sp.vuong reads are on the data scale
    assert float(np.sum(r._llobs)) == pytest.approx(TOBIT_LL, abs=1e-8)


def test_intreg_dollars_matches_stata(data):
    d = data.assign(
        lo=np.where(data["med"] > 0, data["med"], np.nan),
        hi=np.where(data["med"] > 0, data["med"], 0.0),
    )
    r = sp.intreg(d, y_lower="lo", y_upper="hi", x=XS)
    det = r.detail.set_index("variable")
    for name, (b, se) in TOBIT_STATA.items():
        assert det.loc[name, "coefficient"] == pytest.approx(b, rel=1e-8)
        assert det.loc[name, "se"] == pytest.approx(se, rel=1e-8)
    assert r.model_info["lnsigma"] == pytest.approx(TOBIT_LNSIGMA[0], rel=1e-9)
    assert r.model_info["lnsigma_se"] == pytest.approx(TOBIT_LNSIGMA[1], rel=1e-8)
    assert r.model_info["log_likelihood"] == pytest.approx(TOBIT_LL, abs=1e-8)


@pytest.mark.parametrize("factor", [1e-3, 1e6])
def test_tobit_and_intreg_are_scale_equivariant(data, factor):
    """Multiplying the outcome and the limit by ``factor`` multiplies every
    coefficient, sigma and their standard errors by it and shifts the
    log-likelihood by ``-n_uncensored * ln(factor)``."""
    d = data.assign(y2=data["med"] * factor)
    base = sp.tobit(data, y="med", x=XS, ll=0, vce="robust")
    res = sp.tobit(d, y="y2", x=XS, ll=0, vce="robust")
    np.testing.assert_allclose(
        res.detail["coefficient"], factor * base.detail["coefficient"], rtol=1e-9
    )
    np.testing.assert_allclose(res.detail["se"], factor * base.detail["se"], rtol=1e-9)
    n_unc = base.model_info["n_uncensored"]
    assert n_unc == 504
    assert res.model_info["log_likelihood"] == pytest.approx(
        base.model_info["log_likelihood"] - n_unc * np.log(factor), abs=1e-7
    )

    lo = np.where(data["med"] > 0, data["med"], np.nan)
    hi = np.where(data["med"] > 0, data["med"], 0.0)
    # a genuine interval for part of the sample
    wide = (data["id"] % 5 == 0) & (data["med"] > 0)
    lo = np.where(wide, np.floor(lo / 500.0) * 500.0, lo)
    hi = np.where(wide, lo + 500.0, hi)
    b_i = sp.intreg(data.assign(lo=lo, hi=hi), y_lower="lo", y_upper="hi", x=XS)
    r_i = sp.intreg(
        data.assign(lo=lo * factor, hi=hi * factor),
        y_lower="lo",
        y_upper="hi",
        x=XS,
    )
    np.testing.assert_allclose(
        r_i.detail["coefficient"], factor * b_i.detail["coefficient"], rtol=1e-9
    )
    np.testing.assert_allclose(r_i.detail["se"], factor * b_i.detail["se"], rtol=1e-9)
    n_point = b_i.model_info["n_uncensored"]
    assert r_i.model_info["log_likelihood"] == pytest.approx(
        b_i.model_info["log_likelihood"] - n_point * np.log(factor), abs=1e-7
    )


# ---------------------------------------------------------------------------
# xttobit / xtintreg (A5)
# ---------------------------------------------------------------------------

# xtset id
# xttobit med age age2 female, ll(0) intpoints(40)
XTTOBIT_STATA = {
    "age": (256.53515199889, 28.804041659092),
    "age2": (-2.0653524975457, 0.27778820669163),
    "female": (331.8683893649, 93.561980385969),
    "Intercept": (-6948.9138709943, 719.18239416359),
    "sigma_u": (693.23581561612, 64.892846340423),
    "sigma_e": (1102.3639133742, 41.351731616623),
}
XTTOBIT_LL = -4502.9449250218


@pytest.fixture(scope="module")
def xttobit_dollars(data):
    return sp.xttobit(data, "med", XS, id="id", ll=0)


def test_xttobit_dollars_matches_stata(xttobit_dollars):
    """Observed agreement 1e-9 (coefficients) and 1e-8 (standard errors)."""
    r = xttobit_dollars
    assert r.model_info["converged"] is True
    for name, (b, se) in XTTOBIT_STATA.items():
        assert r.params[name] == pytest.approx(b, rel=1e-6)
        assert r.std_errors[name] == pytest.approx(se, rel=1e-6)
    assert r.model_info["log_likelihood"] == pytest.approx(XTTOBIT_LL, abs=1e-6)


def test_xttobit_is_scale_equivariant(data, xttobit_dollars):
    """Outcome in millions of dollars instead of dollars."""
    d = data.assign(y2=data["med"] * 1e-6)
    res = sp.xttobit(d, "y2", XS, id="id", ll=0)
    base = xttobit_dollars
    np.testing.assert_allclose(res.params, 1e-6 * base.params, rtol=1e-8)
    np.testing.assert_allclose(res.std_errors, 1e-6 * base.std_errors, rtol=1e-8)
    n_unc = base.model_info["n_uncensored"]
    assert res.model_info["log_likelihood"] == pytest.approx(
        base.model_info["log_likelihood"] - n_unc * np.log(1e-6), abs=1e-6
    )
    assert res.model_info["rho"] == pytest.approx(base.model_info["rho"], rel=1e-9)
    assert res.model_info["lr_sigma_u0"] == pytest.approx(
        base.model_info["lr_sigma_u0"], rel=1e-8
    )


# ---------------------------------------------------------------------------
# The standardiser and the convergence warning
# ---------------------------------------------------------------------------


def test_standardiser_is_an_exact_reparametrisation():
    rng = np.random.default_rng(5)
    X = np.column_stack(
        [rng.normal(50, 10, 40), np.ones(40), rng.normal(0, 1e4, 40), np.ones(40) * 3]
    )
    std = LocationScaleStandardiser(X, 250.0, intercept=1, n_log_scale=2)
    theta_std = rng.normal(size=6)
    theta = std.to_original(theta_std)
    # same linear index (in units of y) and the two log sds shifted by ln 250
    np.testing.assert_allclose(
        X @ theta[:4], 250.0 * (std.X @ theta_std[:4]), rtol=1e-12
    )
    np.testing.assert_allclose(theta[4:], theta_std[4:] + np.log(250.0), rtol=1e-14)
    np.testing.assert_allclose(std.to_standard(theta), theta_std, rtol=1e-10)
    V_std = np.cov(rng.normal(size=(6, 30)))
    J = std.A
    np.testing.assert_allclose(std.vcov(V_std), J @ V_std @ J.T, rtol=1e-14)
    assert std.loglik(-10.0, 7.0) == pytest.approx(-10.0 - 7.0 * np.log(250.0))
    # centred and scaled columns; the constant column untouched
    np.testing.assert_allclose(std.X[:, 1], 1.0)
    np.testing.assert_allclose(std.X[:, [0, 2]].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(std.X[:, [0, 2]].std(axis=0), 1.0, rtol=1e-12)


def test_ml_fit_flags_a_likelihood_without_a_maximum():
    """``exp``-shaped log-likelihood: increasing for ever, no maximum."""

    def obs(theta):
        return -np.exp(-theta[0]) * np.ones(5) + 0.0 * theta[1]

    theta, scores, H, converged, grad_norm, _ = ml_fit(obs, np.zeros(2), maxiter=5)
    assert converged is False


def test_truncreg_warns_when_the_likelihood_has_no_maximum():
    """Exponential data truncated at zero: the truncated-normal likelihood
    keeps rising as the mean goes to minus infinity and sigma to infinity,
    so there is no maximum. The result must say so, not pass as a fit."""
    rng = np.random.default_rng(7)
    d = pd.DataFrame(
        {"y": 1000.0 * rng.exponential(size=400), "x": rng.normal(size=400)}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sp.truncreg(d, y="y", x=["x"], ll=0)
    assert r.model_info["converged"] is False
    messages = [str(w.message) for w in caught if w.category is ConvergenceWarning]
    assert any("NOT maximum likelihood estimates" in m for m in messages)


# ---------------------------------------------------------------------------
# The book data (skipped without the local cache)
# ---------------------------------------------------------------------------

_CACHE = Path.home() / ".cache" / "mus2-data"


def _book(name: str) -> pd.DataFrame:
    path = _CACHE / f"{name}.dta"
    if not path.exists():
        pytest.skip(f"{path} not available")
    df = pd.read_stata(path, convert_categoricals=False)
    # Stata computes in double; float32 columns would give float32 logs
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(float)
    return df


def test_book_ivprobit_hrs():
    """``ivprobit ins $x (linc = retire sretire)`` on mus217hrs.

    Stata 18: se(linc) 0.372692078 (OIM), 0.385213174 (robust). Ours is
    0.372692616 / 0.385214082 whether age enters raw, with age2 / 1000 or
    centred (the three agree to 1.5e-8), so the remaining 1.4e-6 / 2.4e-6
    is the accuracy of Stata's numerical second derivatives on the raw
    scale. Before the fix: 0.418895 / 0.493403.
    """
    d = _book("mus217hrs")
    d["linc"] = np.log(d["hhincome"].where(d["hhincome"] > 0))
    x = [
        "female",
        "age",
        "age2",
        "educyear",
        "married",
        "hisp",
        "white",
        "chronic",
        "adl",
        "hstatusg",
    ]
    r = sp.ivprobit(d, "ins", x=x, endog="linc", instruments=["retire", "sretire"])
    # Stata stops at g'(-H)^{-1}g < 1e-5; its estimate is 2e-6 standard
    # errors (1.4e-6 relative) from the point where our score vanishes.
    assert r.params["ins:linc"] == pytest.approx(-0.533825175924117, rel=5e-6)
    assert r.std_errors["ins:linc"] == pytest.approx(0.372692078471684, rel=5e-6)
    assert r.std_errors["ins:age"] == pytest.approx(0.124030115558015, rel=5e-6)
    assert r.std_errors["ins:age2"] == pytest.approx(0.000908018038346355, rel=5e-6)
    assert r.model_info["log_likelihood"] == pytest.approx(-5407.71510609148, abs=1e-7)
    rob = sp.ivprobit(
        d, "ins", x=x, endog="linc", instruments=["retire", "sretire"], vce="robust"
    )
    assert rob.std_errors["ins:linc"] == pytest.approx(0.385213173530288, rel=5e-6)


def test_book_truncreg_ambexp():
    """``truncreg ambexp age female educ blhisp totchr ins, ll(0)`` on
    mus219mepsambexp, expenditure in dollars.

    Stata 18: age 28484.4078, se 8296.8975, ll -23265.7042557606. The
    likelihood is nearly flat (the fitted mean is 21 sigma below the
    truncation point), Stata's tightened run does not converge, and its
    estimate is 4e-5 from ours; our log-likelihood is the higher one.
    Before the fix: age -7384.4, ll -23589, converged False.
    """
    d = _book("mus219mepsambexp")
    r = _quiet(
        sp.truncreg,
        d,
        y="ambexp",
        x=["age", "female", "educ", "blhisp", "totchr", "ins"],
        ll=0,
    )
    assert r.model_info["converged"] is True
    assert r.params["age"] == pytest.approx(28484.4078247472, rel=2e-4)
    assert r.std_errors["age"] == pytest.approx(8296.89750684633, rel=2e-4)
    assert r.model_info["sigma"] == pytest.approx(17536.0374594387, rel=2e-4)
    ll_stata = -23265.7042557606
    assert r.diagnostics["log_likelihood"] >= ll_stata - 1e-9
    assert r.diagnostics["log_likelihood"] == pytest.approx(ll_stata, abs=1e-6)
