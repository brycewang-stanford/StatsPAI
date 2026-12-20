"""Seeded normal draws and the blip solver of the dynamic-regime estimators."""

import warnings

import numpy as np
import pytest

from statspai.core._mvn import cholesky_psd, draw_mvn
from statspai.dtr._stacked import solve_blip
from statspai.exceptions import IdentificationFailure

COV = np.array([[4.0, 1.2, 0.0], [1.2, 1.0, -0.3], [0.0, -0.3, 0.5]])


def test_factor_is_the_cholesky_factor():
    np.testing.assert_array_equal(cholesky_psd(COV), np.linalg.cholesky(COV))


def test_a_singular_covariance_keeps_its_null_direction():
    A = np.array([[1.0, 0.0], [2.0, 0.0], [-1.0, 3.0]])
    cov = A @ A.T
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        L = cholesky_psd(cov)
    np.testing.assert_allclose(L @ L.T, cov, atol=1e-12)
    draws = draw_mvn(np.random.default_rng(0), np.zeros(3), cov, 50)
    # the second coordinate is twice the first in every draw
    np.testing.assert_allclose(draws[:, 1], 2 * draws[:, 0], atol=1e-10)


def test_an_indefinite_matrix_is_reported():
    with pytest.warns(RuntimeWarning, match="not positive semi-definite"):
        cholesky_psd(np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_draws_are_the_mean_plus_the_factor_times_standard_normals():
    mean = np.array([1.0, -2.0, 0.5])
    z = np.random.default_rng(7).standard_normal((4, 3))
    draws = draw_mvn(np.random.default_rng(7), mean, COV, 4)
    np.testing.assert_allclose(draws, mean + z @ np.linalg.cholesky(COV).T, rtol=1e-14)
    one = draw_mvn(np.random.default_rng(7), mean, COV)
    np.testing.assert_allclose(one, draws[0], rtol=1e-14)


def _stage(n=400):
    rng = np.random.default_rng(3)
    H = np.column_stack([np.ones(n), rng.normal(size=n)])
    A = rng.integers(0, 2, n).astype(float)
    return H, A, np.full(n, 0.5), H @ np.array([1.0, 2.0]) * A


def test_blip_solves_its_estimating_equation():
    H, A, pi, u = _stage()
    psi = solve_blip(H, A, pi, u)
    np.testing.assert_allclose(psi, [1.0, 2.0], rtol=1e-12)


def test_collinear_history_leaves_the_blip_unchanged():
    H, A, pi, u = _stage()
    wide = np.column_stack([H, 3.0 * H[:, 1]])
    with pytest.warns(UserWarning, match="not unique"):
        psi = solve_blip(wide, A, pi, u)
    np.testing.assert_allclose(wide @ psi, H @ np.array([1.0, 2.0]), atol=1e-10)


def test_one_action_at_a_stage_is_refused():
    H, A, pi, u = _stage()
    with pytest.raises(IdentificationFailure, match="same action"):
        solve_blip(H, np.ones_like(A), pi, u)


def test_unpenalised_lasso_is_least_squares():
    from statspai.tmle._l1_fits import lasso_fit

    H, _, _, u = _stage(60)
    X = np.column_stack([H[:, 1], H[:, 1] ** 2])
    beta, b0 = lasso_fit(X, u, 0.0)
    ols = np.linalg.lstsq(np.column_stack([np.ones(60), X]), u, rcond=None)[0]
    np.testing.assert_allclose(np.append(b0, beta), ols, rtol=1e-10)
    # a penalty above the largest correlation leaves the mean
    beta, b0 = lasso_fit(X, u, 1e3)
    assert not beta.any()
    assert b0 == pytest.approx(u.mean())
