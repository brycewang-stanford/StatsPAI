"""Weights in ``sp.match(method="nnmatch")``: metric and matched sets.

Numbers come from hand calculation or from ``nnmatch`` under Stata 18, run as
a black box; the Stata commands are quoted next to them.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.matching._nnmatch_weighted import (
    counted_weights,
    weighted_metric_transform,
    weighted_neighbour_sets,
)

# input double(y x1 x2 w) byte t ... end; save small
SMALL = pd.DataFrame(
    [
        (3.0, 1.0, 2.0, 1.50, 1),
        (4.5, 2.5, 0.5, 0.50, 1),
        (6.0, 4.0, 3.5, 2.00, 1),
        (1.0, 0.5, 1.0, 0.75, 0),
        (2.0, 1.5, 3.0, 0.50, 0),
        (2.5, 3.0, 1.5, 1.25, 0),
        (4.0, 3.5, 4.0, 0.25, 0),
        (5.0, 5.0, 2.5, 1.00, 0),
        (3.5, 2.0, 0.0, 2.00, 0),
    ],
    columns=["y", "x1", "x2", "w", "t"],
)

# nnmatch y t x1 x2 [pw=w], tc(att) m(1) robust(1) [metric(maha)] keep(ks)
# di %21.16g _b[SATT] " " %21.16g e(se);  use ks;  list id index dist
# ``dist`` is a squared distance in single precision; pairs are 0-based here.
STATA = {
    "ivariance": (
        1.325000003166497,
        1.284004878340869,
        {
            (0, 3): 0.652835488,
            (0, 4): 0.652835488,
            (1, 8): 0.250773638,
            (2, 6): 0.250773638,
            (2, 7): 1.00309455,
        },
    ),
    "mahalanobis": (
        1.325000003166497,
        1.328042240930261,
        {
            (0, 3): 0.590765595,
            (0, 4): 0.590765595,
            (1, 8): 0.193116471,
            (2, 6): 0.497289181,
            (2, 7): 1.98915672,
        },
    ),
}


def _sets(rows, pool, need, w, dtol=1e-8, **kw):
    rows, pool = (
        a[:, None] if a.ndim == 1 else a
        for a in (np.asarray(rows, dtype=float), np.asarray(pool, dtype=float))
    )
    need = np.full(len(rows), float(need))
    out = weighted_neighbour_sets(rows, pool, need, np.asarray(w, float), dtol, **kw)
    return [s.tolist() for s in out]


def test_metric_by_hand():
    # Weighted mean 7/4, centred values -7/4, -3/4, 5/4.
    X = np.array([[0.0], [1.0], [3.0]])
    w = np.array([1.0, 1.0, 2.0])
    # 3/2 * (49/16 + 9/16 + 2 * 25/16) / 4 = 81/32
    z = weighted_metric_transform(X, "ivariance", w)
    assert (z[1, 0] - z[0, 0]) ** 2 == pytest.approx(32 / 81, rel=1e-13)
    # (49 + 9 + 25) / 16 / 2 = 83/32: the weights act through the mean only
    z = weighted_metric_transform(X, "mahalanobis", w)
    assert (z[1, 0] - z[0, 0]) ** 2 == pytest.approx(32 / 83, rel=1e-13)
    np.testing.assert_array_equal(weighted_metric_transform(X, "euclidean", w), X)


@pytest.mark.parametrize("metric", ["ivariance", "mahalanobis"])
def test_small_sample_matches_stata(metric):
    b, se, dist = STATA[metric]
    X = SMALL[["x1", "x2"]].to_numpy()
    w = SMALL["w"].to_numpy()
    Z = weighted_metric_transform(X, metric, w)
    # Stata's Mahalanobis matrix divides by n, ours by n - 1.
    scale = 9 / 8 if metric == "mahalanobis" else 1.0
    sets = _sets(Z[:3], Z[3:], 1, w[3:])
    assert {(i, j + 3) for i, s in enumerate(sets) for j in s} == set(dist)
    for (i, j), d in dist.items():
        # nine digits are listed
        assert scale * np.sum((Z[i] - Z[j]) ** 2) == pytest.approx(d, rel=2e-7)

    r = sp.match(
        SMALL,
        y="y",
        treat="t",
        covariates=["x1", "x2"],
        method="nnmatch",
        weights="w",
        estimand="ATT",
        metric=metric,
        n_matches=1,
        vce_nn=1,
        se_type="sample",
    )
    # By hand 3 - 1.4, 4.5 - 3.5, 6 - 4.8 with weights 1.5, 0.5, 2: 1.325.
    assert r.estimate == pytest.approx(1.325, rel=1e-13)
    # Stata stores the matched means in single precision, hence 1e-7.
    assert r.estimate == pytest.approx(b, rel=1e-7)
    assert r.se == pytest.approx(se, rel=1e-7)


@pytest.mark.parametrize(
    "w, stata, exact",
    [
        # One treated unit at x = 0, controls at x = 1, 2, 3, 4 with these
        # weights: nnmatch y t x [pw=w], tc(att) m(1) keep(k); count if id==5
        ([0.7, 0.2, 0.1, 1.0], 4, 3),
        ([0.9, 0.1, 1.0, 1.0], 3, 2),
        ([0.35, 0.65, 1.0, 1.0], 3, 2),
        ([0.5, 0.5, 1.0, 1.0], 2, 2),
        ([0.18, 0.72, 0.1, 1.0], 3, 3),
        ([1 - 5e-8, 1.0, 1.0, 1.0], 2, 2),
        ([1 - 2e-8, 1.0, 1.0, 1.0], 1, 2),
    ],
)
def test_weights_that_sum_to_the_target(w, stata, exact):
    pool = [1.0, 2.0, 3.0, 4.0]
    assert _sets([0.0], pool, 1, w, dtol=0.0)[0] == list(range(stata))
    assert _sets([0.0], pool, 1, w, dtol=1e-8)[0] == list(range(exact))
    np.testing.assert_array_equal(
        counted_weights(np.array(w), 0.0), np.array(w, np.float32).astype(float)
    )
    np.testing.assert_array_equal(counted_weights(np.array(w), 1e-8), w)


def test_dtol_zero_adds_weights_as_stata_macros_do():
    # Controls at x = 1, ..., 10 with weights w, treated units at x = 0 (the
    # 11th row) and 112, ..., 116:
    #   nnmatch y t x [pw=w], tc(att) m(1) keep(k)
    #   use k; count if id==11    ->  9
    # The first eight single-precision weights sum to exactly 1 in double
    # precision. Stata still takes a ninth unit, because it carries the
    # running total as decimal text.
    w = np.array([0.17, 0.18, 0.14, 0.07, 0.13, 0.11, 0.13, 0.07, 1.0, 1.0])
    assert np.cumsum(w.astype(np.float32).astype(float))[7] == 1.0
    pool = np.arange(1.0, 11.0)
    assert _sets([0.0], pool, 1, w, dtol=0.0) == [list(range(9))]
    assert _sets([0.0], pool, 1, w, dtol=1e-8) == [list(range(8))]


def test_dtol_zero_keeps_ties_on_a_grid():
    # Stata, treated units in rows 1-3 and controls in rows 4-8:
    #   nnmatch y t x1 x2 [pw=w], tc(att) m(1) metric(maha) keep(k)
    #   di %21.16g _b[SATT]  ->  -36.71428592594302
    #   use k; list id index  ->  1: 4 8, 2: 4 8, 3: 4 7
    # Unit 1 is equally far from rows 4 and 8, one step left or right on x1.
    # In double precision the two distances can differ in the last bit.
    x = [(2, 3), (2, 3), (3, 2), (3, 3), (0, 0), (0, 3), (3, 1), (1, 3)]
    df = pd.DataFrame(x, columns=["x1", "x2"], dtype=float)
    df["w"] = [1.0, 1.5, 1.0, 1.0, 1.5, 1.0, 1.0, 1.5]
    df["t"] = [1, 1, 1, 0, 0, 0, 0, 0]
    df["y"] = np.arange(1.0, 9.0) ** 2
    w = df["w"].to_numpy()
    Z = weighted_metric_transform(df[["x1", "x2"]].to_numpy(), "mahalanobis", w)
    for dtol in (0.0, 1e-8):
        sets = _sets(Z[:3], Z[3:], 1, w[3:], dtol=dtol)
        assert [[j + 4 for j in s] for s in sets] == [[4, 8], [4, 8], [4, 7]]
        r = sp.match(
            df,
            y="y",
            treat="t",
            covariates=["x1", "x2"],
            method="nnmatch",
            weights="w",
            estimand="ATT",
            metric="mahalanobis",
            n_matches=1,
            vce="iid",
            dtol=dtol,
        )
        assert r.estimate == pytest.approx(-36.71428592594302, rel=1e-7)


def test_integer_weights_equal_duplicated_rows():
    # A unit of weight 3 is three copies of it: copies are tied, so they are
    # matched together, and the matched mean of the outcome is the same.
    rng = np.random.default_rng(4)
    for draw in range(20):
        pool = rng.integers(0, 4, (30, 2)).astype(float)
        rows = rng.integers(0, 4, (15, 2)).astype(float)
        y = rng.normal(size=30)
        w = rng.integers(1, 5, 30)
        long = np.repeat(np.arange(30), w)
        m = 1 + draw % 6
        weighted = _sets(rows, pool, m, w)
        copies = _sets(rows, pool[long], m, np.ones(long.size))
        for s, c in zip(weighted, copies):
            assert sorted(set(long[c].tolist())) == s
            assert np.average(y[s], weights=w[s]) == pytest.approx(
                y[long[c]].mean(), rel=1e-12
            )


def test_too_little_weight_uses_every_available_unit():
    pool = [1.0, 2.0, 3.0]
    w = [0.5, 0.5, 0.5]
    assert _sets([0.0], pool, 2, w) == [[0, 1, 2]]
    assert _sets([0.0], pool, 2, w, caliper=2.0) == [[0, 1]]  # inclusive
    assert _sets([0.0], pool, 2, w, caliper=0.5) == [[]]
    cell = {"exact_rows": np.array([1]), "exact_pool": np.array([0, 1, 1])}
    assert _sets([0.0], pool, 1, w, **cell) == [[1, 2]]
    assert _sets([0.0], [], 1, []) == [[]]


def test_undefined_metric_is_refused():
    # Stata: nnmatch y t x1 x2 dup [pw=w], metric(maha) stops with r(506).
    x = SMALL[["x1", "x2"]].to_numpy()
    w = SMALL["w"].to_numpy()
    for extra in (x[:, 0], 2 * x[:, 0] + x[:, 1], np.full(9, 0.1)):
        with pytest.raises(MethodIncompatibility, match="singular"):
            weighted_metric_transform(np.column_stack([x, extra]), "mahalanobis", w)
    with pytest.raises(MethodIncompatibility, match="zero weighted variance"):
        weighted_metric_transform(np.column_stack([x, np.full(9, 0.1)]), "ivariance", w)
