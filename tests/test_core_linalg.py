"""``core/_linalg``: rank decisions that do not depend on units.

A design with total assets in yuan (1e12) next to a constant has full rank.
``numpy.linalg.lstsq`` calls it deficient from a few hundred rows on and drops
the constant. The functions here repair that and nothing else: numpy's answer
is returned bit for bit whenever it is right.
"""

import numpy as np
import pytest

from statspai.core._linalg import lstsq, matrix_rank, pinv


@pytest.fixture(scope="module")
def design():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(2000), rng.normal(size=(2000, 2))])
    return X, X @ [1.0, 2.0, -3.0] + rng.normal(size=2000)


UNITS = np.array([1.0, 1.0, 1e15])


def test_ordinary_matrices_get_numpys_answer(design):
    X, y = design
    for ours, ref in zip(lstsq(X, y), np.linalg.lstsq(X, y, rcond=None)):
        np.testing.assert_array_equal(ours, ref)
    np.testing.assert_array_equal(pinv(X), np.linalg.pinv(X))
    np.testing.assert_array_equal(pinv(X.T @ X), np.linalg.pinv(X.T @ X))
    assert matrix_rank(X) == 3


def test_very_large_units_scale_the_answer(design):
    X, y = design
    far = X * UNITS
    assert np.linalg.lstsq(far, y, rcond=None)[2] < 3  # numpy drops a column
    b, resid, rank, _ = lstsq(far, y)
    ref = np.linalg.lstsq(X, y, rcond=None)
    np.testing.assert_allclose(b * UNITS, ref[0], rtol=1e-10)
    np.testing.assert_allclose(resid, ref[1], rtol=1e-10)
    assert rank == matrix_rank(far) == 3
    V = pinv(far.T @ far) * np.outer(UNITS, UNITS)
    np.testing.assert_allclose(V, np.linalg.inv(X.T @ X), rtol=1e-8, atol=1e-14)
    P = pinv(far) * UNITS[:, None]
    np.testing.assert_allclose(P, np.linalg.pinv(X), rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("scale", [1.0, 1e12, 1e-12])
def test_a_dependent_column_stays_dependent(design, scale):
    X, y = design
    D = np.column_stack([X, scale * (X[:, 1] - 2 * X[:, 2])])
    assert matrix_rank(D) == 3
    b, _, rank, _ = lstsq(D, y)
    assert rank == 3
    fit = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(D @ b, fit, atol=1e-9 * np.abs(fit).max())


def test_rounding_noise_is_not_revived(design):
    """A regressor swept out by fixed effects is a column near 1e-16."""
    X, y = design
    noise = np.random.default_rng(5).normal(size=2000) * 1e-16
    D = np.column_stack([X, noise])
    assert matrix_rank(D) == np.linalg.matrix_rank(D) == 3
    assert lstsq(D, y)[2] == 3
    np.testing.assert_array_equal(lstsq(D, y)[0], np.linalg.lstsq(D, y, rcond=None)[0])
    G = D.T @ D
    np.testing.assert_array_equal(pinv(G), np.linalg.pinv(G))


def test_an_information_matrix_of_either_sign(design):
    X, _ = design
    H = -(X * UNITS).T @ (X * UNITS)
    np.testing.assert_allclose(
        pinv(H) * np.outer(UNITS, UNITS),
        -np.linalg.inv(X.T @ X),
        rtol=1e-8,
        atol=1e-14,
    )


def test_shapes_and_empty_inputs():
    wide = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(pinv(wide), np.linalg.pinv(wide))
    assert matrix_rank(wide) == np.linalg.matrix_rank(wide)
    np.testing.assert_array_equal(
        lstsq(wide, np.ones(2))[0], np.linalg.lstsq(wide, np.ones(2), rcond=None)[0]
    )
    two = np.column_stack([np.ones(5), np.arange(5.0) * 1e14])
    Y = np.column_stack([np.arange(5.0), np.ones(5)])
    assert lstsq(two, Y)[0].shape == (2, 2)


def test_a_stack_of_matrices_is_inverted_one_by_one(design):
    X, _ = design
    G = X.T @ X
    far = G * np.outer(UNITS, UNITS)
    stack = np.stack([G, 2.0 * G, far]).reshape(3, 1, 3, 3)
    got = pinv(stack)
    assert got.shape == stack.shape
    np.testing.assert_array_equal(got[:2], np.linalg.pinv(stack[:2]))
    for i in range(3):
        np.testing.assert_array_equal(got[i, 0], pinv(stack[i, 0]))
    # numpy alone loses two of the three columns in these units
    assert np.linalg.matrix_rank(far) < 3
    np.testing.assert_allclose(
        got[2, 0] * np.outer(UNITS, UNITS), np.linalg.inv(G), rtol=1e-9, atol=1e-18
    )
    wide = np.stack([X[:2], 2.0 * X[:2]])
    np.testing.assert_array_equal(pinv(wide), np.linalg.pinv(wide))
    np.testing.assert_array_equal(matrix_rank(stack), [[3], [3], [3]])
