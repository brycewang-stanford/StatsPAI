"""Known truth and edge cases: serially correlated spatial panels, ``sp.rwtest``."""

import itertools

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIError,
)


def _ring(n):
    W = np.zeros((n, n))
    for i in range(n):
        W[i, (i + 1) % n] = W[i, (i - 1) % n] = 0.5
    return W


def _panel(N, T, lam=0.4, psi=0.5, su=0.7, rho=0.0, seed=0):
    rng = np.random.default_rng(seed)
    W = _ring(N)
    a = rng.normal(size=(N, T))
    v = np.empty((N, T))
    v[:, 0] = a[:, 0] / np.sqrt(1 - psi**2)
    for t in range(1, T):
        v[:, t] = psi * v[:, t - 1] + a[:, t]
    u = su * rng.normal(size=(N, 1)) + np.linalg.solve(np.eye(N) - lam * W, v)
    x = rng.normal(size=(N, T))
    y = np.linalg.solve(np.eye(N) - rho * W, 1 + 0.5 * x + u)
    df = pd.DataFrame(
        {
            "id": np.repeat(np.arange(N), T),
            "t": np.tile(np.arange(T), N),
            "x": x.ravel(),
            "y": y.ravel(),
        }
    )
    return df, W


def _fit(df, W, **kw):
    return sp.spatial_panel(df, "y ~ x", entity="id", time="t", W=W, **kw)


def test_all_parameters_are_recovered():
    df, W = _panel(150, 10, rho=0.3, seed=1)
    res = _fit(df, W, model="sac", effects="re", serial="ar1")
    truth = {"const": 1.0, "x": 0.5, "rho": 0.3, "lambda": 0.4, "psi": 0.5}
    for name, val in truth.items():
        assert abs(res.params[name] - val) < 3.5 * res.std_errors[name], name
    comp = res.variance_components
    assert abs(comp["sigma_u"] - 0.7) < 3.5 * comp["se_sigma_u"]
    assert abs(comp["sigma_e"] - 1.0) < 3.5 * comp["se_sigma_e"]
    assert res.sigma2 == pytest.approx(comp["sigma_e"] ** 2, rel=1e-12)
    assert "psi" in res.summary() and "sigma_u" in res.summary()


def test_same_model_as_the_existing_random_effects_fit():
    """Without serial correlation both engines maximise one likelihood."""
    df, W = _panel(16, 6, psi=0.0, seed=3)
    a = _fit(df, W, model="sem", effects="re")
    b = _fit(df, W, model="sem", effects="re", W_error=W)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-8)
    np.testing.assert_allclose(a.params, b.params, atol=1e-6)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-4)
    for key in ("sigma_u", "sigma_e", "se_sigma_u", "se_sigma_e"):
        assert a.variance_components[key] == pytest.approx(
            b.variance_components[key], rel=1e-4
        )


def test_pooled_linear_model_is_least_squares():
    df, W = _panel(12, 5)
    res = _fit(df, W, model="linear", effects="pooled")
    X = np.column_stack([np.ones(len(df)), df["x"]])
    b = np.linalg.lstsq(X, df["y"], rcond=None)[0]
    np.testing.assert_allclose(res.params, b, rtol=1e-10)
    e = df["y"] - X @ b
    assert res.sigma2 == pytest.approx(float(e @ e) / len(df), rel=1e-10)


def test_nesting_of_the_error_structures():
    df, W = _panel(30, 7, seed=4)
    ll = {
        k: _fit(df, W, model="sem", effects="re", unit_effects=k).log_likelihood
        for k in ("independent", "kkp", "general")
    }
    assert ll["general"] >= max(ll["independent"], ll["kkp"]) - 1e-8
    full = _fit(df, W, model="sem", effects="re", serial="ar1").log_likelihood
    for kw in (
        dict(model="sem", effects="re"),
        dict(model="sem", effects="pooled", serial="ar1"),
        dict(model="linear", effects="re", serial="ar1"),
    ):
        assert _fit(df, W, **kw).log_likelihood <= full + 1e-8


def test_zero_unit_variance_is_reported():
    df, W = _panel(20, 6, su=0.0, psi=0.6, seed=4)
    with pytest.warns(AssumptionWarning, match="estimated as zero"):
        res = _fit(df, W, model="sem", effects="re", serial="ar1")
    pooled = _fit(df, W, model="sem", effects="pooled", serial="ar1")
    assert res.variance_components["sigma_u"] == 0.0
    assert np.isnan(res.variance_components["se_sigma_u"])
    np.testing.assert_allclose(res.params, pooled.params, rtol=1e-7)
    np.testing.assert_allclose(res.std_errors, pooled.std_errors, rtol=1e-5)


def test_lag_model_slope_errors_include_the_uncertainty_of_rho():
    df, W = _panel(25, 6, rho=0.4, seed=5)
    kw = dict(model="sar", effects="re", serial="ar1")
    joint = _fit(df, W, **kw)
    known = _fit(df, W, vce="gls", **kw)
    np.testing.assert_allclose(joint.params, known.params, rtol=1e-12)
    assert joint.std_errors["const"] > known.std_errors["const"]


def test_intercept_only_and_index_and_row_order():
    df, W = _panel(15, 5, seed=6)
    a = sp.spatial_panel(
        df, "y ~ 1", entity="id", time="t", W=W, model="sar", effects="pooled"
    )
    assert list(a.params.index) == ["const", "rho"]
    shuffled = df.sample(frac=1.0, random_state=0)
    b = sp.spatial_panel(
        shuffled, "y ~ 1", entity="id", time="t", W=W, model="sar", effects="pooled"
    )
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)


@pytest.mark.parametrize(
    "kw, word",
    [
        (dict(model="linear"), "effects"),
        (dict(model="sar", serial="ar1"), "effects"),
        (dict(model="sem", effects="re", serial="ar2"), "serial"),
        (dict(model="sar", effects="re", unit_effects="kkp"), "spatial"),
        (dict(model="sem", effects="re", unit_effects="other"), "unit_effects"),
        (dict(model="sar", effects="re", W_error=_ring(12)), "W_error"),
        (dict(model="sem", effects="random"), "effects"),
    ],
)
def test_options_that_do_not_combine(kw, word):
    df, W = _panel(12, 5)
    with pytest.raises(MethodIncompatibility, match=word):
        _fit(df, W, **kw)


def test_collinear_regressors_are_omitted():
    # As Stata's spxtregress, which omits one column of a dependent set.
    df, W = _panel(12, 5)
    df["x2"] = 2 * df["x"] + 1
    spec = dict(entity="id", time="t", W=W, model="sem", effects="re", serial="ar1")
    with pytest.warns(UserWarning, match="omitted|dropped"):
        got = sp.spatial_panel(df, "y ~ x + x2", **spec)
    want = sp.spatial_panel(df, "y ~ x", **spec)
    assert list(got.params.index) == list(want.params.index)
    np.testing.assert_allclose(got.params, want.params, rtol=1e-9)
    np.testing.assert_allclose(got.std_errors, want.std_errors, rtol=1e-9)


# ----------------------------------------------------------------- rwtest


def _small():
    rng = np.random.default_rng(3)
    N, T = 6, 7
    df = pd.DataFrame(
        {
            "id": np.repeat(list("abcdef"), T),
            "t": np.tile(np.arange(T), N),
            "e": rng.normal(size=N * T),
        }
    )
    w = np.zeros((N, N))
    for i, j in ((0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5)):
        w[i, j] = 1.0
    return df, w, np.corrcoef(df["e"].to_numpy().reshape(N, T))


def test_rwtest_links_against_every_subset_of_pairs():
    df, w, C = _small()
    iu = np.triu_indices(6, 1)
    r, link = C[iu], w[iu] > 0
    stat = r[link].mean()
    every = np.array([r[list(c)].mean() for c in itertools.combinations(range(15), 6)])
    p = np.mean(every >= stat - 1e-12)
    out = sp.rwtest(
        df,
        "e",
        id="id",
        time="t",
        w=w,
        alternative="greater",
        permutations=9999,
        seed=0,
    )
    assert out["statistic"] == pytest.approx(stat, rel=1e-12)
    assert abs(out["p_value"] - p) < 4 * np.sqrt(p * (1 - p) / 9999) + 1e-4


def test_rwtest_units_against_every_relabelling():
    df, w, C = _small()
    A = (w + w.T) > 0
    iu = np.triu_indices(6, 1)
    stat = C[iu][A[iu]].mean()
    every = np.array(
        [
            C[np.ix_(p, p)][iu][A[iu]].mean()
            for p in map(list, itertools.permutations(range(6)))
        ]
    )
    p = np.mean(every >= stat - 1e-12)
    out = sp.rwtest(
        df,
        "e",
        id="id",
        time="t",
        w=w,
        alternative="greater",
        permutations=9999,
        seed=0,
        permute="units",
    )
    assert abs(out["p_value"] - p) < 4 * np.sqrt(p * (1 - p) / 9999) + 1e-4


@pytest.mark.parametrize("permute", ["links", "units"])
def test_rwtest_size_with_a_common_factor_where_the_cd_test_fails(permute):
    rng = np.random.default_rng(0)
    N, T, reps = 20, 15, 200
    w = np.eye(N, k=1) + np.eye(N, k=-1)
    rejected = cd = 0
    for m in range(reps):
        f = np.cumsum(rng.normal(size=T))
        y = rng.normal(1, 1, (N, 1)) * f + np.cumsum(rng.normal(size=(N, T)), 1)
        df = pd.DataFrame(
            {
                "id": np.repeat(np.arange(N), T),
                "t": np.tile(np.arange(T), N),
                "y": y.ravel(),
            }
        )
        kw = dict(id="id", time="t", w=w)
        rejected += (
            sp.rwtest(df, "y", permutations=99, seed=m, permute=permute, **kw)[
                "p_value"
            ]
            <= 0.1
        )
        if m < 40:
            cd += sp.pcdtest(df, "y", **kw).pvalue <= 0.1
    # binomial standard error at 10 %: 0.021
    assert abs(rejected / reps - 0.1) < 0.07
    assert cd / 40 > 0.5


def test_rwtest_accepts_a_labelled_matrix_and_refuses_bad_input():
    df, w, _ = _small()
    kw = dict(id="id", time="t", seed=0)
    lab = pd.DataFrame(w, index=list("abcdef"), columns=list("abcdef"))
    a = sp.rwtest(df, "e", w=w, **kw)
    b = sp.rwtest(df, "e", w=lab.iloc[::-1, ::-1], **kw)
    assert a["p_value"] == b["p_value"]
    with pytest.raises(DataInsufficient):
        sp.rwtest(df, "e", w=np.zeros((6, 6)), **kw)
    for bad in (
        dict(test="lm"),
        dict(alternative="onesided"),
        dict(permute="all"),
        dict(order=0),
        dict(formula="e ~ 1"),
    ):
        with pytest.raises(StatsPAIError):
            sp.rwtest(df, "e", w=w, **bad, **kw)
