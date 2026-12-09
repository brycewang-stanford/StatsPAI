"""``sp.mle`` on badly scaled and domain-restricted likelihoods (batch 6).

Two problem reports (Gould, Pitblado and Poi, *Maximum Likelihood
Estimation with Stata*, 5th ed., ex. 2.6; Blair, Coppock and Humphreys,
*Research Design in the Social Sciences*, declaration 19.2):

* heteroskedastic normal with ``ln sigma = g1 * price + g0`` (``price`` in
  dollars, so ``g1`` ~ 1e-5): finite differences with steps tied to
  ``max(1, |theta|)`` stopped at ll -195.13918 and said converged, and
  the complex-step safety check rejected a complex-safe likelihood;
* a beta mixture written with ``scipy.special.gammaln`` (finite-difference
  derivatives): the quasi-Newton search left the parameter space.

References are Stata 18 ``mlexp`` on the fixture CSVs
(``tests/reference_parity/_fixtures/b6_mle_auto.csv`` = ``sysuse auto``
columns; ``b6_mle_beta_mixture.csv`` holds two draws of the book's
``draw_19_2``: ``draw == 9`` is the ninth draw from ``default_rng(1)`` (the
report's), ``draw == 101`` the first of the book's 100 simulations, where
plain Newton steps from the non-concave start also left the domain)::

    import delimited using b6_mle_auto.csv, clear asdouble
    mlexp (ln(normalden(mpg, {xb: weight displacement _cons},
                        exp({lns: price _cons}))))

    import delimited using b6_mle_beta_mixture.csv, clear asdouble
    mlexp (ln({a=.5}*betaden({k=2}*.75,{k}*.25,y) + (1-{a})*betaden({k}*
          (z*{d=.5}+(1-z)*(1-{d})),{k}*(1-z*{d}-(1-z)*(1-{d})),y))) ///
          if draw == 9       // and if draw == 101

Stata takes its Hessian by numerical differences, about 2.5e-8 (relative)
from the exact one here, so standard errors are compared at 1e-6.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln, loggamma

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility

_FIX = Path(__file__).parent / "reference_parity" / "_fixtures"

# ---------------------------------------------------------------- het normal
_AUTO = pd.read_csv(_FIX / "b6_mle_auto.csv")
_Y = _AUTO["mpg"].to_numpy(float)
_X = np.column_stack([_AUTO["weight"], _AUTO["displacement"], np.ones(74)]).astype(
    float
)
_P = np.column_stack([_AUTO["price"], np.ones(74)]).astype(float)
_START = {
    "weight": 0.0,
    "displacement": 0.0,
    "_cons": float(_Y.mean()),
    "lns_price": 0.0,
    "lns_cons": float(np.log(_Y.std())),
}
# mlexp: e(ll), _b, _se
_HET_LL = -195.1388726730014866
_HET_B = [
    -0.0065244134242460053,
    0.0041361434785799085,
    40.19515993936617093,
    0.0000128780274346028,
    1.138676934455824519,
]
_HET_SE = [
    0.0011369596396866087,
    0.0099908524503048348,
    1.974628208225410964,
    0.000029389396827857,
    0.1989666418612662524,
]


def _het_ll(t: np.ndarray) -> np.ndarray:
    lns = _P @ t[3:]
    z = (_Y - _X @ t[:3]) / np.exp(lns)
    return -0.5 * np.log(2 * np.pi) - 0.5 * z**2 - lns


def _het_scores(t: np.ndarray) -> np.ndarray:
    lns = _P @ t[3:]
    e = np.exp(-lns)
    z = (_Y - _X @ t[:3]) * e
    return np.column_stack([_X * (z * e)[:, None], _P * (z**2 - 1)[:, None]])


def _het_hessian(t: np.ndarray) -> np.ndarray:
    lns = _P @ t[3:]
    e = np.exp(-lns)
    z = (_Y - _X @ t[:3]) * e
    hbb = -(_X * (e**2)[:, None]).T @ _X
    hbg = -(_X * (2 * z * e)[:, None]).T @ _P
    hgg = -(_P * (2 * z**2)[:, None]).T @ _P
    return np.block([[hbb, hbg], [hbg.T, hgg]])


@pytest.mark.parametrize("derivatives", ["numeric", "complex", "auto"])
def test_hetnormal_reaches_the_mlexp_maximum(derivatives: str) -> None:
    fit = sp.mle(_het_ll, _START, derivatives=derivatives)
    assert fit.model_info["converged"] is True
    # 'complex' was refused before: the check's own differences were 7% off
    expected = "numeric" if derivatives == "numeric" else "complex"
    assert fit.model_info["derivatives"] == expected
    np.testing.assert_allclose(fit.diagnostics["log_likelihood"], _HET_LL, rtol=1e-12)
    np.testing.assert_allclose(fit.params.to_numpy(), _HET_B, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(fit.std_errors), _HET_SE, rtol=1e-6)


def test_hetnormal_analytic_gradient_hessian_is_exact() -> None:
    # With gradient= the Hessian is a difference of the analytic scores; at
    # steps scaled to each parameter it matches the closed-form Hessian to
    # 1e-8 (the step 1e-6 * max(1, |theta|) left the price coefficient's
    # standard error 1e-4 short).
    fit = sp.mle(_het_ll, _START, gradient=_het_scores)
    theta = fit.params.to_numpy()
    se_exact = np.sqrt(np.diag(np.linalg.inv(-_het_hessian(theta))))
    np.testing.assert_allclose(np.asarray(fit.std_errors), se_exact, rtol=1e-8)
    np.testing.assert_allclose(theta, _HET_B, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(fit.std_errors), _HET_SE, rtol=1e-6)


def test_converged_flag_follows_the_newton_criterion() -> None:
    # Stata's rule g'(-H)^{-1} g < 1e-5, evaluated here with the exact
    # derivatives at the reported point, must agree with the flag.
    for maxiter in (1, 500):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = sp.mle(_het_ll, _START, derivatives="numeric", maxiter=maxiter)
        theta = fit.params.to_numpy()
        g = _het_scores(theta).sum(axis=0)
        H = _het_hessian(theta)
        concave = bool(np.all(np.linalg.eigvalsh(-H) > 0))
        decrement = float(g @ np.linalg.solve(-H, g))
        assert fit.model_info["converged"] is (concave and decrement < 1e-5)
    assert fit.model_info["converged"] is True


def test_unsafe_loglik_still_refused_for_complex_step() -> None:
    def ll(t: np.ndarray) -> np.ndarray:
        t = np.real(t).astype(float)  # drops the imaginary part
        return _het_ll(t)

    with pytest.raises(MethodIncompatibility, match="complex-safe"):
        sp.mle(ll, _START, derivatives="complex")
    fit = sp.mle(ll, _START)
    assert fit.model_info["derivatives"] == "numeric"
    np.testing.assert_allclose(fit.params.to_numpy(), _HET_B, rtol=1e-6)


# -------------------------------------------------------------- beta mixture
_BETA = pd.read_csv(_FIX / "b6_mle_beta_mixture.csv")
# draw: (e(ll), _b[/k /d /a], _se[/k /d /a]) from mlexp
_BETA_REF = {
    9: (
        109.4589210937205053,
        [1.934629520743464504, 0.7879218336214639518, 0.3718100926766124137],
        [0.2820210405579997581, 0.0358219255110125076, 0.0895240286317142558],
    ),
    101: (
        104.6499675437156611,
        [1.979368884081375901, 0.7854034190962118078, 0.4990898450924245999],
        [0.2578431788914160583, 0.036116254450782842, 0.0719570390850645114],
    ),
}


def _mixture(lg):
    def lbeta_pdf(y, a, b):
        return lg(a + b) - lg(a) - lg(b) + (a - 1) * np.log(y) + (b - 1) * np.log1p(-y)

    def ll(theta: np.ndarray, d: pd.DataFrame) -> np.ndarray:
        k, delta, a = theta
        z, y = d["Z"].to_numpy(), d["Y"].to_numpy()
        m = z * delta + (1 - z) * (1 - delta)
        return np.log(
            a * np.exp(lbeta_pdf(y, k * 0.75, k * 0.25))
            + (1 - a) * np.exp(lbeta_pdf(y, k * m, k * (1 - m)))
        )

    return ll


@pytest.mark.parametrize("draw", [9, 101])
@pytest.mark.parametrize(
    "lg, mode",
    [(gammaln, "numeric"), (loggamma, "complex")],
    ids=["gammaln", "loggamma"],
)
def test_beta_mixture_matches_mlexp(lg, mode: str, draw: int) -> None:
    # gammaln is not complex-safe, so derivatives are finite differences,
    # and it stays finite at a negative shape, so only short steps keep the
    # search inside d in (0, 1); draw 9 used to end at k = 8.5e-5,
    # d = 66655.6
    ll_ref, b_ref, se_ref = _BETA_REF[draw]
    d = _BETA[_BETA["draw"] == draw]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = sp.mle(_mixture(lg), {"k": 2.0, "d": 0.5, "a": 0.5}, data=d)
    assert fit.model_info["derivatives"] == mode
    assert fit.model_info["converged"] is True
    # 1e-10: the maximum is flat, and the stopping point moves the
    # log likelihood by 2e-12 between BLAS builds (Linux, Python 3.10)
    np.testing.assert_allclose(fit.diagnostics["log_likelihood"], ll_ref, rtol=1e-10)
    np.testing.assert_allclose(fit.params.to_numpy(), b_ref, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(fit.std_errors), se_ref, rtol=1e-6)


@pytest.mark.parametrize("derivatives", ["numeric", "complex"])
def test_step_halving_keeps_a_scale_positive(derivatives: str) -> None:
    # normal likelihood in sigma itself: log(sigma) is NaN for sigma < 0, so
    # the first Newton steps from sigma = 0.1 must be halved; the maximum is
    # the sample mean and the ddof=0 standard deviation.
    y = 3.0 + 2.0 * np.random.default_rng(0).normal(size=300)

    def ll(t: np.ndarray) -> np.ndarray:
        return -0.5 * np.log(2 * np.pi) - np.log(t[1]) - 0.5 * ((y - t[0]) / t[1]) ** 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = sp.mle(ll, [0.0, 0.1], derivatives=derivatives)
    assert fit.model_info["converged"] is True
    np.testing.assert_allclose(fit.params.to_numpy(), [y.mean(), y.std()], rtol=1e-9)
