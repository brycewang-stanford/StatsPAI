"""What a small regression in a fresh process pays for, besides the regression.

The helpers here replace a slower route to the same number, so each is held
against that route.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai import _deferred as light
from statspai.core._missing_cells import all_missing, complete_rows, has_missing


def _same(ours, scipys):
    np.testing.assert_array_equal(ours, scipys)
    assert type(ours) is type(scipys)


VALUES = np.r_[
    np.random.default_rng(0).standard_t(2, 2000),
    [0.0, 1e-300, -40, 40, 1e5, -1e5, np.inf, -np.inf, np.nan],
]
LEVELS = np.r_[np.random.default_rng(1).random(2000), 0.0, 1.0, 1e-300, -0.1, np.nan]
DFS = [1, 2, 3.7, 10, 97, 1e4, 1e9, 0.3, np.inf, 0, -1, np.nan]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "method", ["cdf", "sf", "pdf", "logpdf", "logcdf", "logsf", "ppf", "isf"]
)
def test_normal_functions_are_those_of_scipy_stats(method):
    ours, theirs = getattr(light.norm, method), getattr(stats.norm, method)
    x = LEVELS if method in ("ppf", "isf") else VALUES
    _same(ours(x), theirs(x))
    _same(ours(x.astype("f4")), theirs(x.astype("f4")))
    _same(ours(x, 1.0, 2.0), theirs(x, 1.0, 2.0))
    _same(ours(x, scale=2.0), theirs(x, scale=2.0))
    for scalar in (0.25, np.float32(0.3), 1, True, np.nan):
        _same(ours(scalar), theirs(scalar))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("df", DFS)
def test_t_chi2_and_f_are_those_of_scipy_stats(df):
    for name in ("t", "chi2"):
        ours, theirs = getattr(light, name), getattr(stats, name)
        for method in ("sf", "cdf"):
            for x in (VALUES, 1.7, 3):
                got = getattr(ours, method)(x, df)
                _same(got, getattr(theirs, method)(x, df))
                _same(getattr(ours, method)(x, df=df), got)
        for q in (LEVELS, LEVELS[:2000], 0.95):
            _same(ours.ppf(q, df), theirs.ppf(q, df))
    for df2 in (1, 5, 88.5, 1e6, np.inf, 0, np.nan):
        for method in ("sf", "cdf"):
            for x in (VALUES, 1.7):
                got = getattr(light.f, method)(x, df, df2)
                _same(got, getattr(stats.f, method)(x, df, df2))
        _same(light.f.ppf(0.95, df, df2), stats.f.ppf(0.95, df, df2))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("nc", [0, 1e-3, 2.5, 80.0, -1, np.nan])
def test_the_noncentral_chi_square_is_that_of_scipy_stats(nc):
    """The critical value of the effective F and the power of a pre-trends test."""
    ours, theirs = light.stats.ncx2, stats.ncx2
    for df in (1, 3.7, 25):
        for x in (VALUES, 7.8):
            want = theirs.sf(x, df, nc)
            np.testing.assert_allclose(ours.sf(x, df, nc), want, rtol=1e-12)
            np.testing.assert_allclose(ours.sf(x, df=df, nc=nc), want, rtol=1e-12)
        for q in (LEVELS[:200], 0.95):
            want = theirs.ppf(q, df, nc)
            np.testing.assert_allclose(ours.ppf(q, df, nc), want, rtol=1e-9)


def test_t_takes_one_df_per_coefficient():
    df = np.array([3.0, np.inf, 9.5])
    _same(light.t.sf(np.ones(3), df), stats.t.sf(np.ones(3), df))
    _same(light.t.ppf(0.975, df), stats.t.ppf(0.975, df))


@pytest.fixture
def mixed_frame():
    return pd.DataFrame(
        {
            "f": [1.0, np.nan, 3.0, 4.0],
            "full": [1.0, 2.0, 3.0, 4.0],
            "i": [1, 2, 3, 4],
            "b": [True, False, True, False],
            "o": ["a", None, "c", "d"],
            "c": pd.Categorical(["a", "b", None, "a"]),
            "I": pd.array([1, None, 3, 4], dtype="Int64"),
            "t": pd.to_datetime(["2020-01-01", None, "2020-01-03", "2020-01-04"]),
            "nan": np.full(4, np.nan),
            "none": [None] * 4,
            "late": [np.nan, np.nan, np.nan, 1.0],
        }
    )


def test_missing_cell_helpers_agree_with_pandas(mixed_frame):
    d = mixed_frame
    for name in d:
        assert has_missing(d[name]) == bool(d[name].hasnans), name
        assert all_missing(d[name]) == bool(d[name].isna().all()), name
        assert all_missing(d[name].iloc[:0])  # as pandas says of an empty column
    for size in (1, 2, 3):
        for names in itertools.combinations(d.columns, size):
            want = d[list(names)].notna().all(axis=1).to_numpy()
            np.testing.assert_array_equal(complete_rows(d, list(names)), want)


def test_complete_rows_reads_a_duplicated_column_name():
    d = pd.DataFrame([[1.0, np.nan], [2.0, 3.0]], columns=["x", "x"])
    np.testing.assert_array_equal(complete_rows(d, ["x"]), [False, True])


def test_an_entirely_missing_column_is_still_named():
    d = pd.DataFrame({"y": np.arange(6.0), "x": np.nan})
    with pytest.raises(sp.exceptions.DataInsufficient, match="'x'"):
        sp.regress("y ~ x", d)


def test_deferred_objects_forward_and_pickle():
    import pickle

    from statspai import _deferred as d

    assert d.stats.norm is d.norm
    assert d.optimize.brentq(lambda x: x - 1, 0, 3) == pytest.approx(1.0)
    assert d.brentq(lambda x: x - 1, 0, 3) == pytest.approx(1.0)
    assert d.issparse(d.sparse.eye(2, format="csr"))
    for name in d.__all__:
        obj = getattr(d, name)
        assert pickle.loads(pickle.dumps(obj)) is obj, name
        assert obj._real() is not None, name
    frozen = d.stats.norm(loc=1.0, scale=2.0)
    assert frozen.cdf(1.0) == 0.5
    with pytest.raises(AttributeError):
        d.stats.no_such_thing
    # a bound method in a table is sent to worker processes by joblib
    assert pickle.loads(pickle.dumps(d.norm.cdf))(0.0) == 0.5


def test_a_regression_in_a_fresh_process_loads_no_heavy_library():
    """``import statspai`` and a regression with its table: numpy, pandas,
    ``scipy.special`` and ``scipy.linalg`` are enough."""
    import subprocess
    import sys

    code = """
import sys
import numpy as np, pandas as pd, scipy.linalg, scipy.special
before = set(sys.modules)  # scipy.linalg of SciPy 1.15 loads scipy.sparse itself
import statspai as sp
r = np.random.default_rng(0)
d = pd.DataFrame(r.normal(size=(60, 2)), columns=["y", "x"])
d["g"] = np.arange(60) % 40
d["b"] = (d["y"] > 0).astype(int)
for vce in ({}, {"vce": "robust"}, {"cluster": "g"}):
    sp.regress("y ~ x", d, **vce).summary()
sp.logit("b ~ x", d).summary()
sp.ivreg("y ~ (x ~ g)", d).summary()
heavy = ("scipy.stats", "scipy.optimize", "scipy.sparse", "numba", "polars",
         "matplotlib", "sklearn", "statsmodels")
print([m for m in heavy if m in sys.modules and m not in before])
"""
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
