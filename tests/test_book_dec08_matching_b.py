"""2026-12-08 book reports: matching distance matrices, limits on full
matching, Crump alpha, Imbens-Rubin specification search and blocking.

Reference values (R optmatch / DOS2 / PSweight, Stata) are in
tests/reference_parity/test_matching_b_dec08_parity.py; the tests here check
identities, invariances and edge cases.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.matching.full import full_match_sets


@pytest.fixture
def small():
    rng = np.random.default_rng(3)
    n = 60
    x = rng.normal(size=n)
    z = (np.arange(n) % 3 == 0).astype(int)
    df = pd.DataFrame({"x": x, "w": rng.normal(size=n), "z": z})
    df["y"] = df["x"] + 2 * df["z"] + rng.normal(size=n)
    return df


# ---------------------------------------------------------------- trimming


def test_trimming_attrs_satisfy_crump_identity():
    rng = np.random.default_rng(42)
    n = 400
    x = rng.normal(size=n)
    ps = 1 / (1 + np.exp(-2.5 * x))
    df = pd.DataFrame({"d": rng.binomial(1, ps), "x": x})
    out = sp.trimming(df, "d", ["x"], ps=pd.Series(ps))
    a, gamma = out.attrs["alpha"], out.attrs["gamma"]
    assert a > 0
    # gamma = 1 / (alpha (1 - alpha))
    assert gamma * a * (1 - a) == pytest.approx(1.0, rel=1e-12)
    # first-order condition: gamma = 2 E[g | g <= gamma] on the kept rows
    g = 1 / (ps * (1 - ps))
    assert gamma == pytest.approx(2 * g[g <= gamma].mean(), rel=1e-10)
    assert out.attrs["n_kept"] + out.attrs["n_dropped"] == n
    assert out.attrs["n_kept"] == len(out)


def test_trimming_attrs_without_trimming():
    ps = np.full(50, 0.5)
    df = pd.DataFrame({"d": np.r_[np.ones(25), np.zeros(25)], "x": 0.0})
    out = sp.trimming(df, "d", ["x"], ps=pd.Series(ps))
    assert out.attrs["alpha"] == 0.0 and out.attrs["gamma"] == np.inf
    assert out.attrs["n_dropped"] == 0


# ---------------------------------------------------------- match_distance


def test_match_distance_dataframe_and_array_give_same_match(small):
    D = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x", "w"]})
    assert D.shape == (20, 40)
    a = sp.optimal_match(small, "z", "y", distance=D)
    b = sp.optimal_match(small, "z", "y", distance=D.to_numpy())
    assert a.ate == pytest.approx(b.ate, abs=0)
    # the pair-matching optimum equals the Hungarian total on the matrix
    from scipy.optimize import linear_sum_assignment

    r, c = linear_sum_assignment(D.to_numpy())
    assert a.distances.sum() == pytest.approx(D.to_numpy()[r, c].sum(), rel=1e-12)


def test_labelled_distance_survives_dropped_rows(small):
    D = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x"]})
    df = small.copy()
    df.loc[df.index[0], "y"] = np.nan  # a treated row without an outcome
    fit = sp.optimal_match(df, "z", "y", distance=D)
    assert fit.n_treated == 19
    arr = sp.optimal_match(df, "z", "y", distance=D.to_numpy())
    assert arr.ate == pytest.approx(fit.ate, abs=0)


def test_match_distance_terms_sum_in_order(small):
    one = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x"]})
    two = sp.match_distance(
        small,
        "z",
        [
            {"type": "mahalanobis", "on": ["x"]},
            {"type": "integer", "on": "z", "penalty": 5},
        ],
    )
    # treated minus control on z is always 1: the integer term adds 5
    np.testing.assert_allclose(two.to_numpy(), one.to_numpy() + 5, rtol=0, atol=1e-12)


def test_ordinary_mahalanobis_is_squared_distance(small):
    D = sp.match_distance(
        small, "z", {"type": "mahalanobis", "on": ["x"], "rank": False}
    )
    x = small["x"].to_numpy()
    t = small["z"].to_numpy() == 1
    expect = (x[t][:, None] - x[~t][None, :]) ** 2 / np.var(x, ddof=1)
    np.testing.assert_allclose(D.to_numpy(), expect, rtol=1e-12)


def test_match_distance_errors(small):
    with pytest.raises(MethodIncompatibility, match="earlier term"):
        sp.match_distance(small, "z", [{"type": "near_exact", "on": "z", "mult": 2}])
    with pytest.raises(MethodIncompatibility, match="width or sd"):
        sp.match_distance(
            small, "z", [{"type": "caliper", "on": "x", "width": 1, "sd": 0.2}]
        )
    with pytest.raises(MethodIncompatibility, match="two_step"):
        sp.match_distance(
            small,
            "z",
            [{"type": "caliper", "on": "x", "linear": True, "two_step": True}],
        )
    with pytest.raises(MethodIncompatibility, match="at least one term"):
        sp.match_distance(small, "z", [])
    with pytest.raises(MethodIncompatibility, match="shape"):
        sp.optimal_match(small, "z", "y", distance=np.zeros((3, 3)))
    bad = np.zeros((20, 40))
    bad[0, 0] = -1
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        sp.full_match(small, "y", "z", distance=bad)


def test_optimal_match_forbidden_row_left_unmatched(small):
    D = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x"]})
    M = D.to_numpy().copy()
    M[4, :] = np.inf
    with pytest.warns(sp.exceptions.AssumptionWarning, match="no permitted"):
        fit = sp.optimal_match(small, "z", "y", distance=M)
    assert fit.n_matched == 19
    from scipy.optimize import linear_sum_assignment

    keep = np.delete(M, 4, axis=0)
    r, c = linear_sum_assignment(keep)
    assert fit.distances.sum() == pytest.approx(keep[r, c].sum(), rel=1e-12)


def test_optimal_match_needs_covariates_or_distance(small):
    with pytest.raises(MethodIncompatibility, match="covariates= or distance="):
        sp.optimal_match(small, "z", "y")


# -------------------------------------------------------- full-match limits


def test_full_match_limits_hold_in_every_set(small):
    D = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x", "w"]})
    fit = sp.full_match(small, "y", "z", distance=D, min_controls=1, max_controls=3)
    sub = fit.subclass.astype(int)
    per = small.loc[sub.index, "z"].groupby(sub).agg(["sum", "size"])
    n_t, n_c = per["sum"], per["size"] - per["sum"]
    assert (n_t == 1).all() and n_c.between(1, 3).all()
    assert fit.n_unmatched == 0
    # the limit costs distance: never below the unrestricted optimum
    free = full_match_sets(D.to_numpy())[2]
    assert fit.total_distance >= free - 1e-9


def test_full_match_default_unchanged_by_matrix_path(small):
    D = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x"]})
    fit = sp.full_match(small, "y", "z", distance=D)
    assert fit.total_distance == pytest.approx(
        full_match_sets(D.to_numpy())[2], abs=1e-12
    )
    # limits that do not bind give the same optimum through the flow solver
    loose = sp.full_match(small, "y", "z", distance=D, min_controls=0, max_controls=40)
    assert loose.total_distance == pytest.approx(fit.total_distance, rel=1e-12)
    assert fit.balance.empty


def test_full_match_infeasible_limits_raise(small):
    D = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x"]})
    # 20 treated need 3 controls each, 40 controls
    with pytest.raises(MethodIncompatibility, match="no full matching"):
        sp.full_match(small, "y", "z", distance=D, min_controls=3, max_controls=3)
    with pytest.raises(MethodIncompatibility, match="min_controls"):
        sp.full_match(small, "y", "z", distance=D, min_controls=2, max_controls=1)
    with pytest.raises(MethodIncompatibility, match="omit_fraction"):
        sp.full_match(small, "y", "z", distance=D, omit_fraction=1.5)


def test_full_match_omit_fraction_counts(small):
    D = sp.match_distance(small, "z", {"type": "mahalanobis", "on": ["x"]})
    fit = sp.full_match(
        small, "y", "z", distance=D, min_controls=1, max_controls=2, omit_fraction=0.5
    )
    assert fit.n_control == 20 and fit.n_treated == 20


# ---------------------------------------------------- Imbens-Rubin search


def test_ps_select_collinear_candidate_never_enters():
    rng = np.random.default_rng(5)
    n = 500
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "x2": 2 * x, "d": rng.binomial(1, 1 / (1 + np.exp(-x)))})
    sel = sp.ps_select(df, "d", candidates=["x", "x2"], quadratic=False)
    assert sel.linear_terms == ["x"]
    last = sel.path.iloc[-1]
    assert last["term"] == "x2" and abs(last["lr"]) < 1e-8 and not last["entered"]
    # the reported fit is the selected logit
    assert sel.loglik == pytest.approx(
        sel.model.diagnostics["Log-Likelihood"], rel=1e-8
    )


def test_ps_select_lr_is_twice_loglik_gain():
    df = sp.datasets.nsw_lalonde()
    sel = sp.ps_select(
        df, "treat", basic=["re75"], candidates=["black"], quadratic=False
    )
    full = sp.logit(data=df, y="treat", x=["re75", "black"])
    base = sp.logit(data=df, y="treat", x=["re75"])
    lr = 2 * (full.diagnostics["Log-Likelihood"] - base.diagnostics["Log-Likelihood"])
    assert sel.path["lr"].iloc[0] == pytest.approx(lr, rel=1e-7)


def test_ps_select_model_has_the_rows_and_terms_of_the_score():
    # Nobody with z = 0 is treated. The score covers those rows, so the model
    # behind it has to as well (sp.logit alone would leave them out).
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    z = (rng.uniform(size=600) < 0.93).astype(float)
    d = (rng.uniform(size=600) < 1 / (1 + np.exp(-0.8 * x))) * z
    df = pd.DataFrame({"d": d, "x": x, "z": z})
    with pytest.warns(UserWarning, match="separation"):
        sel = sp.ps_select(df, "d", candidates=["x", "z"], quadratic=False)
    assert set(sel.terms) == {"x", "z"}
    assert set(sel.model.params.index) == {"Intercept", "x", "z"}
    fitted = np.asarray(sel.model.predict(data=df), dtype=float)
    np.testing.assert_allclose(fitted, sel.pscore, atol=1e-7)


def test_ps_select_errors():
    df = pd.DataFrame({"d": [0, 1] * 10, "x": np.arange(20.0)})
    with pytest.raises(MethodIncompatibility, match="basic= or candidates="):
        sp.ps_select(df, "d")
    with pytest.raises(MethodIncompatibility, match="listed twice"):
        sp.ps_select(df, "d", basic=["x"], candidates=["x"])
    with pytest.raises(MethodIncompatibility, match="0/1"):
        sp.ps_select(df.assign(d=2), "d", candidates=["x"])


def test_ps_blocks_rule_holds():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    ps = 1 / (1 + np.exp(-1.5 * x))
    df = pd.DataFrame({"d": rng.binomial(1, ps), "ps": ps})
    res = sp.ps_blocks(df, "d", "ps", n_min=10)
    tab = res.table
    assert (tab["n_treated"] >= 3).all() and (tab["n_control"] >= 3).all()
    assert ((tab["n_treated"] + tab["n_control"]) >= 10).all()
    assert tab["n_treated"].sum() == df["d"].sum()
    # blocks are numbered in score order and do not overlap
    assert (tab["score_min"].to_numpy()[1:] > tab["score_max"].to_numpy()[:-1]).all()
    lps = np.log(ps / (1 - ps))
    np.testing.assert_allclose(
        tab["score_min"], pd.Series(lps).groupby(res.blocks.values).min(), rtol=0
    )


def test_ps_blocks_does_not_split_when_halves_too_small():
    # strong imbalance but only 4 treated: no half can keep 3 treated
    lps = np.linspace(-3, 3, 40)
    d = np.zeros(40, dtype=int)
    d[-4:] = 1
    df = pd.DataFrame({"d": d, "s": lps})
    res = sp.ps_blocks(df, "d", "s", linearize=False)
    assert res.n_blocks == 1 and abs(res.table["t_stat"].iloc[0]) > 1.96


def test_ps_blocks_errors():
    df = pd.DataFrame({"d": [0, 1] * 10, "ps": np.linspace(0, 1, 20)})
    with pytest.raises(MethodIncompatibility, match="outside"):
        sp.ps_blocks(df, "d", "ps")
    with pytest.raises(MethodIncompatibility, match="rows"):
        sp.ps_blocks(df, "d", [0.5, 0.5])
    with pytest.raises(DataInsufficient):
        sp.ps_blocks(df.assign(ps=0.5), "d", "ps", n_min_treated=11, n_min=12)
