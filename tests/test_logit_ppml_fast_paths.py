"""The short cuts inside ``sp.logit`` / ``sp.probit`` / ``sp.ppmlhdfe``.

Each one replaces a longer computation of the same number, so each is held
against that longer computation, or against an identity it must satisfy.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._vcov import _cluster_score_sums, sandwich_vcov
from statspai.exceptions import MethodIncompatibility
from statspai.regression import _perfect_prediction as pp
from statspai.regression.count import _drop_nested_fe, _twoway_cluster_vcov
from statspai.regression.logit_probit import (
    _BLOCK_ROWS,
    _evaluate,
    _hosmer_lemeshow,
    _null_loglik,
)

LINKS = ["logit", "probit", "cloglog"]


def _binary(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ [-0.3, 0.5, -0.4]))).astype(float)
    return X, y, rng


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("link", LINKS)
def test_score_and_hessian_are_the_derivatives_of_the_likelihood(link, weighted):
    # more rows than one block, and a last block that is not full
    X, y, rng = _binary(2 * _BLOCK_ROWS + 77)
    w = rng.uniform(0.5, 2.0, len(y)) if weighted else None
    b = np.array([-0.2, 0.3, -0.1])
    _, g, H = _evaluate(b, y, X, link, w)
    h = 1e-5
    for j in range(3):
        e = h * np.eye(3)[j]
        up, down = _evaluate(b + e, y, X, link, w), _evaluate(b - e, y, X, link, w)
        # central differences: O(h^2) truncation plus rounding / h
        assert (up[0] - down[0]) / (2 * h) == pytest.approx(g[j], rel=1e-5)
        np.testing.assert_allclose((up[1] - down[1]) / (2 * h), H[j], rtol=1e-6)


@pytest.mark.parametrize("link", LINKS)
def test_blocks_add_up_to_the_expanded_data(link):
    """Integer weights are copies of the row, wherever the blocks fall."""
    X, y, rng = _binary(_BLOCK_ROWS + 500, seed=1)
    w = rng.integers(0, 4, len(y))
    b = np.array([0.1, 0.2, -0.3])
    got = _evaluate(b, y, X, link, w.astype(float))
    want = _evaluate(b, np.repeat(y, w), np.repeat(X, w, axis=0), link)
    for u, v in zip(got, want):
        np.testing.assert_allclose(u, v, rtol=1e-11)


@pytest.mark.parametrize("link", LINKS)
def test_null_likelihood_is_the_one_of_the_constant_alone(link):
    X, y, rng = _binary(700, seed=2)
    df = pd.DataFrame({"y": y, "x": X[:, 1], "w": rng.uniform(0.2, 3.0, len(y))})
    fit = getattr(sp, link)
    for kw, w in (({}, None), ({"weights": "w"}, df["w"].to_numpy())):
        alone = fit("y ~ 1", data=df, **kw)
        full = fit("y ~ x", data=df, **kw)
        assert full.model_info["ll_null"] == pytest.approx(
            alone.model_info["ll"], rel=1e-12
        )
        assert _null_loglik(y, w) == pytest.approx(alone.model_info["ll"], rel=1e-12)
        assert alone.model_info["lr_chi2"] == 0.0


@pytest.mark.parametrize("decimals", [None, 2, 1])
def test_hosmer_lemeshow_is_the_sum_over_its_groups(decimals):
    _, y, rng = _binary(900, seed=3)
    p = rng.uniform(0.05, 0.95, len(y))
    if decimals is not None:
        p = np.round(p, decimals)  # ties stay in one group
    chi2, _ = _hosmer_lemeshow(y, p)
    # 900 rows: the cut points are the means of order statistics 90q, 90q + 1
    s = np.sort(p)
    cuts = [(s[90 * q - 1] + s[90 * q]) / 2 for q in range(1, 10)]
    want = 0.0
    group = np.array([sum(c < v for c in cuts) for v in p])
    for g in set(group):
        o, e, m = y[group == g].sum(), p[group == g].sum(), (group == g).sum()
        want += (o - e) ** 2 / (e * (1 - e / m))
    assert chi2 == pytest.approx(want, rel=1e-11)


def test_a_rare_indicator_is_still_found():
    """Constant on the first rows, perfect on the last ones."""
    X, y, _ = _binary(20_000, seed=4)
    d = np.zeros(len(y))
    d[np.flatnonzero(y == 1)[-3:]] = 1.0
    df = pd.DataFrame({"y": y, "x": X[:, 1], "d": d})
    with pytest.warns(UserWarning, match="d != 0 predicts success perfectly"):
        fit = sp.logit("y ~ x + d", data=df)
    assert fit.model_info["perfect_prediction_omitted"] == ["d"]
    assert fit.model_info["n_perfect_prediction_dropped"] == 3
    rest = sp.logit("y ~ x", data=df[df["d"] == 0])
    assert fit.params["x"] == pytest.approx(rest.params["x"], rel=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_flagged_regressors_do_not_depend_on_the_first_look(seed):
    rng = np.random.default_rng(seed)
    n = 6_000
    y = (rng.random(n) < 0.4).astype(float)
    late = np.arange(n) > 5_000
    X = np.column_stack(
        [
            np.ones(n),
            rng.normal(size=n),
            np.where(late & (y == 1), 1.0, 0.0),
            np.where(late & (y == 0), -2.0, 0.0),
            np.where(late, rng.integers(0, 2, n), 0),
            np.where(y == 1, rng.random(n), -rng.random(n)),
            np.where(y == 1, rng.integers(0, 3, n), 0),
        ]
    )
    group = pp._Columns(X, [f"x{j}" for j in range(7)], range(7))
    want = []
    for j in range(7):
        a, b = X[y == 0, j], X[y == 1, j]
        apart = a.max() <= b.min() or b.max() <= a.min()
        if apart and np.ptp(X[:, j]) > 0:
            want.append(j)
    assert want == [2, 3, 5, 6]
    assert pp._flagged(group, y, np.ones(n, bool)).tolist() == want


def test_cluster_sums_and_labels_of_any_type():
    rng = np.random.default_rng(5)
    n = 400
    scores = rng.normal(size=(n, 3))
    code = rng.integers(0, 12, n)
    bread = np.eye(3)
    want = np.zeros((3, 3))
    for g in np.unique(code):
        s = scores[code == g].sum(axis=0)
        want += np.outer(s, s)
    labels = {
        "int": code,
        "float": code / 7.0,
        "str": np.array([f"c{c}" for c in code]),
        "object": np.array([f"c{c}" for c in code], dtype=object),
        "date": np.datetime64("2020-01-01") + code,
        "mixed": np.array([c if c % 2 else f"c{c}" for c in code], dtype=object),
    }
    for name, lab in labels.items():
        assert _cluster_score_sums(scores, lab).shape == (12, 3), name
        got = sandwich_vcov(bread, scores, clusters=lab, correction="none")
        np.testing.assert_allclose(got, want, rtol=1e-12, err_msg=name)


@pytest.mark.parametrize(
    "bad",
    [
        np.array(["a", None, "b"], dtype=object),
        np.array(["a", np.nan, "b"], dtype=object),
        np.array(["a", pd.NA, "b"], dtype=object),
        np.array(["a", pd.NaT, "b"], dtype=object),
        np.array([1.0, np.nan, 2.0]),
        np.array(["2020-01-01", "NaT", "2021-01-01"], dtype="datetime64[D]"),
    ],
)
def test_a_missing_cluster_label_is_refused(bad):
    with pytest.raises(MethodIncompatibility, match="missing values"):
        sandwich_vcov(np.eye(1), np.ones((3, 1)), clusters=bad)


def test_twoway_meat_is_the_sum_over_clusters():
    rng = np.random.default_rng(6)
    n = 300
    X, mu, res = rng.normal(size=(n, 2)), rng.uniform(0.5, 2, n), rng.normal(size=n)
    a, b = rng.integers(0, 9, n), np.array([f"t{i}" for i in rng.integers(0, 6, n)])

    def meat(keys):
        out = np.zeros((2, 2))
        for key in set(keys):
            s = sum(X[i] * res[i] for i in range(n) if keys[i] == key)
            out += np.outer(s, s)
        return out

    bread = np.linalg.inv(X.T @ (X * mu[:, None]))
    both = list(zip(a.tolist(), b.tolist()))
    want = bread @ (meat(a.tolist()) + meat(b.tolist()) - meat(both)) @ bread * 6 / 5
    np.testing.assert_allclose(_twoway_cluster_vcov(X, mu, res, a, b), want, rtol=1e-10)


def test_nested_effects_are_recognised():
    rng = np.random.default_rng(7)
    unit = rng.integers(0, 40, 500)
    state = unit % 5  # one state per unit
    year = rng.integers(0, 6, 500)
    kept = _drop_nested_fe([unit, state, year])
    assert [k is unit or k is year for k in kept] == [True, True]
    # a unit that moves once is no longer nested
    moved = state.copy()
    moved[np.flatnonzero(unit == unit[0])[-1]] = (state[0] + 1) % 5
    assert len(_drop_nested_fe([unit, moved, year])) == 3
    # of two copies the first stays
    assert len(_drop_nested_fe([unit, unit.copy()])) == 1


@pytest.mark.parametrize("weights", [None, "w"])
def test_ppmlhdfe_solves_the_score_equations_of_every_effect(weights):
    """At the solution the weighted residuals sum to zero in each group and
    are orthogonal to the regressors."""
    rng = np.random.default_rng(8)
    n = 3_000
    df = pd.DataFrame(
        {
            "i": rng.integers(0, 60, n),
            "t": rng.integers(0, 9, n),
            "x": rng.normal(size=n),
            "w": rng.uniform(0.5, 2.0, n),
        }
    )
    df["y"] = rng.poisson(np.exp(0.3 * df["x"] + 0.02 * df["i"] - 0.1 * df["t"]))
    fit = sp.ppmlhdfe("y ~ x | i + t", data=df, weights=weights, cluster="i")
    assert fit.model_info["n_singletons"] == 0
    e = df["y"].to_numpy() - np.asarray(fit.data_info["fitted_values"])
    e = e * (1.0 if weights is None else df["w"].to_numpy())
    size = np.abs(e).sum()
    for g in ("i", "t"):
        assert np.abs(np.bincount(df[g], weights=e)).max() < 1e-9 * size
    assert abs(e @ df["x"].to_numpy()) < 1e-9 * size


def test_ppmlhdfe_reads_text_and_integer_clusters_alike():
    rng = np.random.default_rng(9)
    n = 2_000
    df = pd.DataFrame(
        {
            "i": rng.integers(0, 50, n),
            "t": rng.integers(0, 8, n),
            "x": rng.normal(size=n),
        }
    )
    df["y"] = rng.poisson(np.exp(0.2 * df["x"]))
    df["name"] = "firm " + df["i"].astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.ppmlhdfe("y ~ x | i + t", data=df, cluster="i")
        b = sp.ppmlhdfe("y ~ x | i + t", data=df, cluster="name")
    assert a.std_errors["x"] == pytest.approx(b.std_errors["x"], rel=1e-12)
    assert a.data_info["n_clusters"] == b.data_info["n_clusters"] == 50


# --------------------------------------------------------------------------
# cloglog in the tails
# --------------------------------------------------------------------------


def test_cloglog_terms_match_high_precision_values():
    """Log-likelihood, score and curvature against 60-digit arithmetic."""
    mpmath = pytest.importorskip("mpmath")
    from statspai.regression.logit_probit import _cloglog_terms

    z = np.array([-800.0, -60.0, -35.0, -20.0, -3.0, -0.1, 0.0, 0.7, 2.0, 3.4, 5.0])
    with mpmath.workdps(60):
        for outcome in (0.0, 1.0):
            got = _cloglog_terms(z, np.full(z.size, outcome))
            for i, zi in enumerate(z):
                u = mpmath.exp(mpmath.mpf(float(zi)))
                if outcome:
                    score = u / mpmath.expm1(u)
                    want = (
                        mpmath.log(-mpmath.expm1(-u)),
                        score,
                        score * (1 + u / mpmath.expm1(-u)),
                    )
                else:
                    want = (-u, -u, -u)
                for value, target in zip((g[i] for g in got), want):
                    # absolute for the curvature of a one far in the lower
                    # tail, which is about -u / 2 next to a score of 1
                    assert value == pytest.approx(
                        float(target), rel=1e-12, abs=1e-15
                    ), (outcome, zi)


@pytest.mark.parametrize("value", [-60.0, -500.0])
def test_cloglog_converges_when_a_one_is_nearly_impossible(value):
    """Ones whose fitted probability is close to zero keep their digits.

    ``1 - exp(-exp(z))`` lost them, and the search could run to its limit.
    The solution has to satisfy the first-order conditions.
    """
    rng = np.random.default_rng(3)
    n = 5000
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    index = 0.4 * d["x1"] - 0.6 * d["x2"] - 0.4
    d["y"] = (rng.random(n) < -np.expm1(-np.exp(index))).astype(int)
    d.loc[:1, "y"] = 1
    d["o"] = np.where(np.arange(n) < 2, value, d["x1"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit = sp.cloglog("y ~ o + x2", d)
    assert fit.model_info["converged"]
    assert fit.model_info["n_iter"] < 20

    X = np.column_stack([np.ones(n), d["o"], d["x2"]])
    u = np.exp(X @ fit.params[["Intercept", "o", "x2"]].to_numpy())
    score = X.T @ np.where(d["y"] == 1, u / np.expm1(u), -u)
    assert np.max(np.abs(score / np.abs(X).sum(axis=0))) < 1e-9


def test_cloglog_with_an_outlying_one_matches_stata():
    """Stata 18: ``cloglog y o x2`` on 2,000 rows, two of them outlying."""
    rng = np.random.default_rng(3)
    n = 2000
    x, x2 = rng.normal(size=n), rng.normal(size=n)
    u = rng.random(n)
    y = (u < 1 - np.exp(-np.exp(0.4 * x - 0.6 * x2 - 0.4))).astype(float)
    y[:2] = 1
    d = pd.DataFrame({"y": y, "x2": x2, "o": np.r_[-30.0, -30.0, x[2:]]})
    fit = sp.cloglog("y ~ o + x2", d)
    assert fit.params["o"] == pytest.approx(0.29653988624443889, rel=1e-9)
    assert fit.std_errors["o"] == pytest.approx(0.035411716762154884, rel=1e-9)
    assert fit.params["x2"] == pytest.approx(-0.59716046724954175, rel=1e-9)


@pytest.mark.parametrize("absorb", ["g", "g + h", "g + h + q"])
def test_ppmlhdfe_is_free_of_the_units_of_the_exposure(absorb):
    """An exposure in the thousands put the first step out of range when two
    or more effects were absorbed: no convergence and NaN."""
    rng = np.random.default_rng(3)
    n = 600
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "g": rng.integers(0, 40, n),
            "h": rng.integers(0, 12, n),
            "q": rng.integers(0, 6, n),
            "people": np.exp(rng.normal(size=n)),
        }
    )
    mean = np.exp(0.5 * df.x + rng.normal(size=40)[df.g] * 0.8) * df.people
    df["y"] = rng.poisson(mean).astype(float)
    base = sp.ppmlhdfe("y ~ x", data=df, absorb=absorb, exposure="people")
    for units in (1e-6, 1e5):
        df["rescaled"] = df["people"] * units
        fit = sp.ppmlhdfe("y ~ x", data=df, absorb=absorb, exposure="rescaled")
        assert fit.model_info["converged"]
        assert fit.model_info["iterations"] <= 15
        assert fit.params["x"] == pytest.approx(base.params["x"], rel=1e-9)
        assert fit.std_errors["x"] == pytest.approx(base.std_errors["x"], rel=1e-7)
    # the score equations hold, so it is the maximum and not only the same point
    data = df.loc[df.groupby("g").y.transform("sum") > 0]
    resid = fit.data_info["y"] - fit.data_info["fitted_values"]
    assert len(resid) <= len(data)
    assert abs(np.sum(fit.data_info["X"][:, 0] * resid)) < 1e-6 * data.y.sum()
