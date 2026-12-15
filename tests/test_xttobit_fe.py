"""``sp.xttobit_fe``: minimisers, invariances, recovery, refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import statspai as sp
from statspai.exceptions import IdentificationFailure, MethodIncompatibility
from statspai.panel._trimmed import Pairs, minimise, objective


def _panel(seed, n_units=200, n_periods=4):
    rng = np.random.default_rng(seed)
    i = np.repeat(np.arange(n_units), n_periods)
    a = rng.normal(size=n_units)[i]
    df = pd.DataFrame({"id": i, "t": np.tile(np.arange(n_periods), n_units)})
    df["x1"] = 0.6 * a + rng.normal(size=len(i))
    df["x2"] = rng.normal(size=len(i))
    latent = a + df["x1"] - 0.7 * df["x2"] + rng.normal(size=len(i))
    return df.assign(y=np.maximum(latent, 0), latent=latent)


DATA = _panel(1)


@pytest.mark.parametrize("sample", ["censored", "truncated"])
@pytest.mark.parametrize("loss", ["lsq", "lad"])
def test_minimiser_is_not_improved_by_a_direct_search(sample, loss):
    rng = np.random.default_rng(4)
    y = np.maximum(rng.normal(0.5, 1, size=(150, 2)), 0)
    if sample == "truncated":
        y = y[(y > 0).all(axis=1)]
    p = Pairs(y[:, 0], y[:, 1], rng.normal(size=(len(y), 2)), np.ones(len(y)))
    b = minimise(p, sample, loss)
    best = objective(p, b, sample, loss)
    for start in (b, b + 0.2, np.zeros(2), np.array([1.0, -1.0])):
        other = minimize(
            lambda v: objective(p, v, sample, loss),
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
        )
        assert best <= other.fun + 1e-8


@pytest.mark.parametrize("loss", ["lsq", "lad"])
def test_without_censoring_it_is_the_difference_regression(loss):
    """Far above the limit every pair is inside: OLS / LAD on differences."""
    data = DATA.assign(y=DATA["latent"] + 1e3)
    with pytest.warns(UserWarning, match="nothing is censored"):
        fit = sp.xttobit_fe(
            data, y="y", x=["x1", "x2"], id="id", ll=0, loss=loss, reps=2, seed=0
        )
    assert fit.model_info["n_inside"] == fit.model_info["n_pairs"]
    if loss == "lsq":  # all pairs of a balanced panel: the within estimator
        fe = sp.panel(data, "y ~ x1 + x2", entity="id", time="t", method="fe")
        np.testing.assert_allclose(fit.params, fe.params[["x1", "x2"]], rtol=1e-9)


@pytest.mark.parametrize("sample", ["censored", "truncated"])
def test_limit_from_above_is_the_mirror_image(sample):
    common = dict(x=["x1", "x2"], id="id", sample=sample, reps=20, seed=2)
    low = sp.xttobit_fe(DATA, y="y", ll=0, **common)
    flipped = DATA.assign(y=5 - DATA["y"])
    high = sp.xttobit_fe(flipped, y="y", ul=5, **common)
    np.testing.assert_allclose(high.params, -low.params, rtol=1e-9)
    np.testing.assert_allclose(high.std_errors, low.std_errors, rtol=1e-8)


def test_units_of_measurement():
    base = sp.xttobit_fe(DATA, y="y", x=["x1", "x2"], id="id", ll=0)
    data = DATA.assign(y=DATA["y"] * 1e4, x1=DATA["x1"] * 1e-3)
    other = sp.xttobit_fe(data, y="y", x=["x1", "x2"], id="id", ll=0)
    factor = np.array([1e7, 1e4])
    np.testing.assert_allclose(other.params, base.params * factor, rtol=1e-8)
    np.testing.assert_allclose(other.std_errors, base.std_errors * factor, rtol=1e-8)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"loss": "lad"},
        {"sample": "truncated"},
        {"sample": "truncated", "loss": "lad"},
        {"pairs": "adjacent", "time": "t"},
    ],
)
def test_recovers_the_latent_coefficients(options):
    df = _panel(9, n_units=500)
    boot = options.get("loss") == "lad" or options.get("sample") == "truncated"
    extra = {"reps": 2, "seed": 3} if boot else {}
    fit = sp.xttobit_fe(df, y="y", x=["x1", "x2"], id="id", ll=0, **options, **extra)
    np.testing.assert_allclose(fit.params, [1.0, -0.7], atol=0.16)
    # the within regression of the censored outcome is attenuated
    fe = sp.panel(df, "y ~ x1 + x2", entity="id", time="t", method="fe")
    assert fe.params["x1"] < 0.75


def test_time_invariant_regressors_are_reported():
    data = DATA.assign(z=DATA["id"] % 2)
    fit = sp.xttobit_fe(data, y="y", x=["x1", "z"], id="id", ll=0)
    assert fit.model_info["omitted"] == ["z"]
    assert list(fit.params.index) == ["x1"]
    with pytest.raises(IdentificationFailure, match="no regressor varies"):
        sp.xttobit_fe(data, y="y", x="z", id="id", ll=0)


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "one censoring limit"),
        ({"ll": 0, "ul": 9}, "one censoring limit"),
        ({"ll": 0.5}, "beyond the limit"),
        ({"ll": 0, "pairs": "adjacent"}, "needs time"),
        ({"ll": 0, "loss": "lad", "vce": "robust"}, "densities"),
        ({"ll": 0, "loss": "huber"}, "loss must be"),
    ],
)
def test_refusals(options, message):
    with pytest.raises(MethodIncompatibility, match=message):
        sp.xttobit_fe(DATA, y="y", x=["x1"], id="id", **options)
