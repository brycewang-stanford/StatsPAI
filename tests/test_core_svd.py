"""``core._svd.svd``: numpy's answer, and one when numpy gives up."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._svd import svd

NUMPY = np.linalg.svd


def _gives_up(every):
    """numpy's decomposition, failing at each ``every``-th call."""
    calls = {"n": 0, "failed": 0}

    def fails(a, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] % every == 0:
            calls["failed"] += 1
            raise np.linalg.LinAlgError("SVD did not converge")
        return NUMPY(a, *args, **kwargs)

    return fails, calls


@pytest.fixture()
def repeated_rows():
    A = np.random.default_rng(0).normal(size=(8, 20))
    return A[[0, 1, 1, 2, 3, 3, 3, 4]]


@pytest.mark.parametrize("full", [True, False])
def test_numpy_bit_for_bit_and_the_same_matrix_otherwise(
    repeated_rows, full, monkeypatch
):
    for got, want in zip(svd(repeated_rows, full), NUMPY(repeated_rows, full)):
        np.testing.assert_array_equal(got, want)
    monkeypatch.setattr(np.linalg, "svd", _gives_up(1)[0])
    u, s, vt = svd(repeated_rows, full)
    assert u.shape == (8, 8) and vt.shape == ((20, 20) if full else (8, 20))
    np.testing.assert_allclose((u * s) @ vt[:8], repeated_rows, atol=1e-13)
    np.testing.assert_allclose(vt @ vt.T, np.eye(len(vt)), atol=1e-13)
    assert (np.diff(s) <= 0).all() and (s[5:] < 1e-13).all()


def test_a_missing_entry_is_still_an_error(repeated_rows):
    repeated_rows[2, 3] = np.nan
    with pytest.raises(np.linalg.LinAlgError):
        svd(repeated_rows)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    f, load = np.cumsum(rng.normal(size=(20, 2)), axis=0), rng.uniform(0, 1, (12, 2))
    y = 10 + load @ f.T + rng.normal(0, 0.2, (12, 20))
    y[0, 14:] += 2
    d = pd.DataFrame(
        {"unit": np.repeat(np.arange(12), 20), "t": np.tile(range(20), 12)}
    )
    d["y"], d["x"] = y.ravel(), rng.normal(size=240)
    d["d"] = ((d["unit"] == 0) & (d["t"] >= 14)).astype(int)
    return d


W = dict(outcome="y", unit="unit", time="t", treated_unit=0, treatment_time=14)
FITS = {
    "gsynth": lambda d: sp.synth(
        d, method="gsynth", covariates=["x"], n_factors=2, seed=1, **W
    ),
    "matrix completion": lambda d: sp.synth(d, method="mc", placebo=False, seed=1, **W),
    "fect": lambda d: sp.fect(
        d, y="y", treat="d", unit="unit", time="t", method="ife", r=2
    ),
    "interactive_fe": lambda d: sp.interactive_fe(
        d, y="y", x=["x"], id="unit", time="t", n_factors=2
    ),
}


def _numbers(fit):
    if hasattr(fit, "estimate"):
        return np.array([fit.estimate, fit.se], dtype=float)
    return np.r_[np.asarray(fit.params, float), np.asarray(fit.std_errors, float)]


@pytest.mark.parametrize("name", list(FITS))
def test_an_estimator_survives_a_decomposition_that_gives_up(name, panel, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = _numbers(FITS[name](panel))
        fails, calls = _gives_up(3)
        monkeypatch.setattr(np.linalg, "svd", fails)
        got = _numbers(FITS[name](panel))
    assert calls["failed"] > 0 and np.isfinite(want[0])
    np.testing.assert_allclose(got, want, rtol=1e-7)
