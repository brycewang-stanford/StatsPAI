"""Cross-validation schemes: sp.cv_folds."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

FIX = Path(__file__).parent / "reference_parity" / "_fixtures"
ID, TIME = np.repeat(np.arange(1, 6), 8), np.tile(np.arange(1, 9), 5)
CASES = {
    "loo": dict(n=7, scheme="loo"),
    "resub": dict(n=5, scheme="resubstitution"),
    "origin": dict(
        n=20,
        scheme="rolling_origin",
        first_window=6,
        validation_size=3,
        gap=2,
        batch=4,
    ),
    "origin1": dict(n=9, scheme="rolling_origin", first_window=5),
    "window": dict(
        n=20, scheme="rolling_window", window_size=6, validation_size=3, gap=2, batch=4
    ),
    "pooled_origin": dict(
        scheme="rolling_origin",
        id=ID,
        time=TIME,
        first_window=4,
        validation_size=2,
        gap=1,
    ),
    "pooled_window": dict(
        scheme="rolling_window", time=TIME, window_size=3, validation_size=2, batch=2
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_fixed_schemes_equal_origami(case):
    """R origami 1.0.8, row by row (no random number is involved)."""
    ref = pd.read_csv(FIX / "cv_folds_r.csv", dtype={"rows": str})
    ref = ref[ref["case"] == case]
    got = sp.cv_folds(**CASES[case])
    assert len(got) == ref["fold"].nunique()
    for _, row in ref.iterrows():
        rows = got[int(row["fold"])][0 if row["role"] == "train" else 1]
        assert rows.tolist() == [int(v) for v in row["rows"].split()]


def test_every_origami_case_is_compared():
    ref = pd.read_csv(FIX / "cv_folds_r.csv")
    assert set(ref["case"]) == set(CASES)


def test_kfold_splits_the_sample_evenly_and_within_strata():
    strata = np.r_[np.zeros(40, int), np.ones(13, int)]
    cv = sp.cv_folds(n_folds=5, strata=strata)
    ids = cv.fold_indices
    assert np.ptp(np.bincount(ids)) <= 1
    for s in (0, 1):
        assert np.ptp(np.bincount(ids[strata == s], minlength=5)) <= 1
    for train, valid in cv:
        assert np.array_equal(np.sort(np.r_[train, valid]), np.arange(53))


def test_clusters_are_never_split():
    g = np.random.default_rng(0).integers(0, 12, 90)
    for scheme in ("kfold", "loo", "montecarlo", "bootstrap"):
        cv = sp.cv_folds(scheme=scheme, cluster=g, n_folds=4)
        for train, valid in cv:
            assert not set(g[train]) & set(g[valid])
            assert np.array_equal(np.sort(valid), np.flatnonzero(np.isin(g, g[valid])))
    assert len(sp.cv_folds(scheme="loo", cluster=g)) == len(np.unique(g))


def test_monte_carlo_and_bootstrap_shares():
    """A bootstrap resample leaves out (1 - 1/n)^n of the rows on average."""
    n = 200
    mc = sp.cv_folds(n, "montecarlo", n_folds=7, validation_share=0.25)
    assert [(t.size, v.size) for t, v in mc] == [(150, 50)] * 7
    boot = sp.cv_folds(n, "bootstrap", n_folds=400, random_state=3)
    share = np.array([v.size / n for _, v in boot])
    expected = (1 - 1 / n) ** n
    assert abs(share.mean() - expected) < 4 * share.std() / 20
    assert all(t.size == n for t, _ in boot)
    assert not boot.is_partition


def test_rolling_crossed_with_folds_of_units():
    """Every fold trains on other units' past and validates on later periods."""
    rng = np.random.default_rng(1)
    order = rng.permutation(len(ID))
    ident, time = ID[order], TIME[order]
    cv = sp.cv_folds(
        scheme="rolling_origin",
        id=ident,
        time=time,
        n_folds=5,
        first_window=4,
        validation_size=2,
        gap=1,
    )
    assert len(cv) == 5 * 2
    seen = []
    for train, valid in cv:
        assert not set(ident[train]) & set(ident[valid])
        assert time[train].max() + 1 + 1 == time[valid].min()
        assert (train.size, valid.size) in {(4 * 4, 2), (4 * 5, 2)}
        seen += [(i, t) for i, t in zip(ident[valid], time[valid])]
    assert sorted(set(seen)) == sorted(product(range(1, 6), (6, 7, 8)))


def test_folds_drive_scikit_learn_and_the_super_learner():
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_predict

    rng = np.random.default_rng(5)
    X = rng.normal(size=(60, 2))
    y = X[:, 0] + rng.normal(size=60)
    cv = sp.cv_folds(60, n_folds=4)
    pred = cross_val_predict(LinearRegression(), X, y, cv=cv)
    by_hand = np.empty(60)
    for train, valid in cv:
        Z = np.c_[np.ones(train.size), X[train]]
        b = np.linalg.lstsq(Z, y[train], rcond=None)[0]
        by_hand[valid] = np.c_[np.ones(valid.size), X[valid]] @ b
    np.testing.assert_allclose(pred, by_hand, atol=1e-12)


def test_same_seed_same_folds():
    a = sp.cv_folds(50, "bootstrap", n_folds=3, random_state=9)
    b = sp.cv_folds(50, "bootstrap", n_folds=3, seed=9)
    assert all(np.array_equal(x, y) for p, q in zip(a, b) for x, y in zip(p, q))


@pytest.mark.parametrize(
    "kwargs, words",
    [
        (dict(n=10, scheme="vfold"), "unknown scheme"),
        (dict(), "number of rows"),
        (dict(n=10, scheme="rolling_origin"), "first_window"),
        (
            dict(n=10, scheme="rolling_origin", first_window=3, n_folds=3),
            "no id",
        ),
        (dict(n=3, id=[1, 2, 3]), "not used"),
        (dict(n=4, cluster=[1, 1, 2, 2], strata=[0, 1, 0, 0]), "within a cluster"),
        (dict(n=10, scheme="montecarlo", validation_share=1.0), "validation_share"),
        (dict(n=10, n_folds=2.5), "whole number"),
    ],
)
def test_refusals(kwargs, words):
    with pytest.raises(MethodIncompatibility, match=words):
        sp.cv_folds(**kwargs)


def test_too_few_rows():
    with pytest.raises(DataInsufficient, match="cannot fill"):
        sp.cv_folds(4, n_folds=5)
    with pytest.raises(DataInsufficient, match="first fold needs 9"):
        sp.cv_folds(8, "rolling_window", window_size=6, validation_size=3)
    with pytest.raises(MethodIncompatibility, match="no single fold id"):
        sp.cv_folds(8, "rolling_origin", first_window=6).fold_indices
