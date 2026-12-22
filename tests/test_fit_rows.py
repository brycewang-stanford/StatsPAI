"""Standard errors computed after a fit read the rows of the fit.

``sp.cr2_se(fit, data, cluster=...)`` and its relatives pair the residuals of
the fit with a column of ``data``.  A frame sorted between the two calls used
to pair every residual with another row's cluster without a word.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._fit_rows import fit_rows
from statspai.exceptions import MethodIncompatibility

N = 240


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(24), 10)
    out = pd.DataFrame({"g": g, "t": np.tile(np.arange(10), 24)})
    out["x"] = rng.normal(size=24)[g] + rng.normal(size=N)
    out["z"] = out["x"] + rng.normal(size=N)
    out["lat"] = (30 + rng.uniform(0, 5, 24))[g]
    out["lon"] = (-100 + rng.uniform(0, 5, 24))[g]
    out["y"] = 1 + 0.5 * out["x"] + rng.normal(size=24)[g] + rng.normal(size=N)
    return out


AFTER = {
    "cr2_se": lambda r, d: sp.cr2_se(r, d, cluster="g").std_errors,
    "jackknife_se": lambda r, d: sp.jackknife_se(r, d, cluster="g").std_errors,
    "twoway_cluster": lambda r, d: sp.twoway_cluster(r, d, "g", "t").std_errors,
    "moulton": lambda r, d: sp.moulton(r, d, cluster="g").std_errors,
    "conley": lambda r, d: sp.conley(
        r, d, lat="lat", lon="lon", dist_cutoff=100
    ).std_errors,
    "wild_cluster_boot": lambda r, d: pd.Series(
        sp.wild_cluster_boot(r, d, cluster="g", variable="x", n_boot=99, seed=1)[
            "se_cluster"
        ]
    ),
}


@pytest.mark.parametrize("name", sorted(AFTER))
def test_a_frame_sorted_after_the_fit(name, df):
    se = AFTER[name]
    fit = sp.regress("y ~ x", data=df)
    want = se(fit, df)
    other = df.sample(frac=1, random_state=3)
    # the labels say which row is which
    pd.testing.assert_series_equal(se(fit, other), want, rtol=1e-12)
    # without them the residuals cannot be paired with a cluster
    with pytest.raises(MethodIncompatibility, match="order of the fit"):
        se(fit, other.reset_index(drop=True))
    # new labels on the same rows are no obstacle
    pd.testing.assert_series_equal(
        se(fit, df.set_axis(np.arange(N)[::-1], axis=0)), want, rtol=1e-12
    )


@pytest.mark.parametrize("name", sorted(AFTER))
def test_rows_the_fit_dropped(name, df):
    """The full frame gives what the frame of complete rows gives."""
    se = AFTER[name]
    holes = df.copy()
    holes.loc[[3, 77, 150], "x"] = np.nan
    fit = sp.regress("y ~ x", data=holes)
    want = se(fit, holes.dropna())
    pd.testing.assert_series_equal(se(fit, holes), want, rtol=1e-12)
    pd.testing.assert_series_equal(
        se(fit, holes.sample(frac=1, random_state=3)), want, rtol=1e-12
    )


def test_absorbed_effects_and_instruments(df):
    """The outcome of the fit is known although ``y`` is stored demeaned."""
    other = df.sample(frac=1, random_state=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = sp.feols("y ~ x | t", data=df)
        iv = sp.ivreg("y ~ (x ~ z)", data=df)
    for fit in (fe, iv):
        assert fit_rows(fit, df, N, "t") is df
        assert fit_rows(fit, other, N, "t").equals(df)
        with pytest.raises(MethodIncompatibility):
            fit_rows(fit, other.reset_index(drop=True), N, "t")


def test_a_transformed_outcome_is_used_by_position(df):
    """``np.exp(y)`` is no column, so the order cannot be checked."""
    fit = sp.regress("np.exp(y) ~ x", data=df)
    assert fit_rows(fit, df, N, "t") is df


def test_score_test_refuses_other_rows():
    rng = np.random.default_rng(0)
    n, J = 150, 3
    d = pd.DataFrame({"id": np.repeat(np.arange(n), J), "c": rng.normal(size=n * J)})
    d["w"] = rng.normal(size=n * J)
    u = (d["c"] + rng.gumbel(size=n * J)).to_numpy().reshape(n, J)
    d["ch"] = (u == u.max(axis=1, keepdims=True)).astype(int).ravel()
    fit = sp.clogit(data=d, y="ch", x=["c"], group="id")
    want = sp.score_test(fit, data=d, add=["w"])["statistic"]
    other = d.sample(frac=1, random_state=1)
    assert sp.score_test(fit, data=other, add=["w"])["statistic"] == want
    with pytest.raises(MethodIncompatibility, match="order of the fit"):
        sp.score_test(fit, data=other.reset_index(drop=True), add=["w"])
