"""sp.local_gp: known surfaces, the full Gaussian process, and refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _surface(n=1500, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.uniform(size=(n, 2)), columns=["a", "b"])
    d["truth"] = np.sin(6 * d.a) * np.cos(3 * d.b)
    d["y"] = d.truth + noise * rng.normal(size=n)
    return d


def test_design_of_all_rows_is_the_full_gaussian_process():
    d = _surface(60, noise=0.1)
    new = _surface(5, seed=9)
    fit = sp.local_gp(
        d, "y", ["a", "b"], end=60, lengthscale=0.3, nugget=0.05, scale=False
    )
    got = fit.predict_table(new)
    X, Z = d[["a", "b"]].to_numpy(), new[["a", "b"]].to_numpy()

    def corr(A, B):
        return np.exp(-((A[:, None] - B[None]) ** 2).sum(axis=2) / 0.3)

    K = corr(X, X) + 0.05 * np.eye(60)
    r = d.y.to_numpy() - d.y.mean()
    k = corr(Z, X)
    mean = d.y.mean() + k @ np.linalg.solve(K, r)
    tau2 = r @ np.linalg.solve(K, r) / 60
    s2 = tau2 * (1.05 - np.einsum("ij,ij->i", k, np.linalg.solve(K, k.T).T))
    np.testing.assert_allclose(got["prediction"], mean, rtol=1e-9)
    np.testing.assert_allclose(got["scale"], s2, rtol=1e-8)
    np.testing.assert_allclose(got["sd"] ** 2, s2 * 60 / 58, rtol=1e-8)


def test_greedy_rows_minimise_the_predictive_variance():
    # every step checked against the variance formula evaluated from scratch
    d = _surface(80)
    X = d[["a", "b"]].to_numpy()
    at = np.array([0.4, 0.6])
    fit = sp.local_gp(
        d, "y", ["a", "b"], start=3, end=12, lengthscale=0.2, nugget=1e-3, scale=False
    )
    chosen = list(fit.local_design(pd.DataFrame({"a": [0.4], "b": [0.6]}))[0])

    def variance(rows):
        D = ((X[rows][:, None] - X[rows][None]) ** 2).sum(axis=2)
        K = np.exp(-D / 0.2) + 1e-3 * np.eye(len(rows))
        k = np.exp(-((X[rows] - at) ** 2).sum(axis=1) / 0.2)
        return 1.001 - k @ np.linalg.solve(K, k)

    assert sorted(chosen[:3]) == sorted(
        np.argsort(((X - at) ** 2).sum(axis=1))[:3].tolist()
    )
    for m in range(3, 12):
        left = [i for i in range(80) if i not in chosen[:m]]
        v = [variance(chosen[:m] + [i]) for i in left]
        assert left[int(np.argmin(v))] == chosen[m]


def test_noiseless_surface_is_recovered():
    d, new = _surface(), _surface(40, seed=5)
    alc = sp.local_gp(d, "y", ["a", "b"], end=30)
    error = alc.predict(new) - new.truth
    assert np.abs(error).max() < 5e-3  # the surface has range 2


def test_noisy_surface_intervals_cover_and_the_nugget_finds_the_noise():
    d, new = _surface(noise=0.2), _surface(120, noise=0.2, seed=5)
    fit = sp.local_gp(d, formula="y ~ a + b", design="nn", end=60, nugget="estimate")
    got = fit.predict_table(new)
    inside = (new.y > got.lower) & (new.y < got.upper)
    assert 0.88 <= inside.mean() <= 0.99  # 95 percent, binomial sd 2 points
    # the outcome's own noise has sd 0.2; predictions are closer to the truth
    assert np.sqrt(np.mean((got.prediction - new.truth) ** 2)) < 0.1
    assert abs(got.sd.median() - 0.2) < 0.04


def test_units_do_not_matter_when_scaled():
    d, new = _surface(400), _surface(5, seed=2)
    one = sp.local_gp(d, "y", ["a", "b"], end=20).predict(new)
    e = d.assign(a=1000 * d.a + 5, y=10 * d.y - 3)
    two = sp.local_gp(e, "y", ["a", "b"], end=20).predict(
        new.assign(a=1000 * new.a + 5)
    )
    np.testing.assert_allclose(two, 10 * one - 3, rtol=1e-6)


def test_mode_beats_every_grid_value():
    from statspai.ml.local_gp import _Local

    d = _surface(300, noise=0.1)
    fit = sp.local_gp(d, "y", ["a", "b"], end=40, nugget="estimate")
    new = pd.DataFrame({"a": [0.2], "b": [0.9]})
    got = fit.predict_table(new).iloc[0]
    rows = fit.local_design(new)[0]
    local = _Local(fit._X[rows], fit._z[rows])
    best = local.value(got.lengthscale, got.nugget, *fit._priors)[0]
    for v in np.geomspace(fit._priors[0].low, fit._priors[0].high, 25):
        for g in np.geomspace(1e-6, fit._priors[1].high, 12):
            assert local.value(v, g, *fit._priors)[0] <= best + 1e-8


def test_missing_predictors_give_missing_predictions():
    d = _surface(100)
    fit = sp.local_gp(d, "y", ["a", "b"], end=10)
    got = fit.predict_table(pd.DataFrame({"a": [0.5, np.nan], "b": [0.5, 0.5]}))
    assert got.prediction.notna().tolist() == [True, False]
    assert "Local design      : 10 rows" in fit.summary()
    assert fit.tidy().index.tolist() == ["lengthscale", "nugget"]


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"design": "mspe"}, MethodIncompatibility),
        ({"start": 10, "end": 10}, MethodIncompatibility),
        ({"end": 500}, DataInsufficient),
        ({"nugget": 0.0}, MethodIncompatibility),
        ({"lengthscale": "mle"}, MethodIncompatibility),
        ({"close": 5}, MethodIncompatibility),
    ],
)
def test_refusals(kwargs, error):
    with pytest.raises(error, match="local_gp"):
        sp.local_gp(_surface(100), "y", ["a", "b"], **kwargs)
