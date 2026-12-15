"""Known-truth and edge-case tests of ``sp.tebalance``,
``sp.matched_set_balance`` and ``sp.g_computation(cluster=)``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import norm

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(7)
    n = 300
    x, z = rng.normal(size=n), rng.normal(size=n)
    e = np.exp(np.column_stack([np.zeros(n), 0.6 * x, 0.3 * z + 0.4 * x * z]))
    e /= e.sum(axis=1, keepdims=True)
    m = (rng.uniform(size=n)[:, None] > e.cumsum(axis=1)).sum(axis=1)
    y = 1 + 0.5 * (m == 1) + x + rng.normal(size=n)
    cl = np.repeat(np.arange(30), 10)
    return pd.DataFrame({"m": m, "d": (m == 1) * 1, "x": x, "z": z, "y": y, "cl": cl})


def _brute_force_criterion(gamma, X, m, J, link):
    """``N g' S^-1 g`` with the covariance of the moments obtained by summing
    over the treatment levels a unit could have had."""
    n, k = X.shape
    eta = X @ gamma.reshape(J - 1, k).T
    if link == "probit":
        p1 = norm.cdf(eta[:, 0])
        P = np.column_stack([1 - p1, p1])
    else:
        P = np.exp(np.column_stack([np.zeros(n), eta]))
        P /= P.sum(axis=1, keepdims=True)

    def moments(level):
        """Score and balance moments of every row if it had got ``level``."""
        hit = np.broadcast_to((np.arange(J) == level) * 1.0, P.shape)
        if link == "probit":
            score = (hit[:, 1] - p1) * norm.pdf(eta[:, 0]) / (P[:, 0] * p1)
            score = score[:, None]
        else:
            score = hit[:, 1:] - P[:, 1:]
        balance = hit[:, 1:] / P[:, 1:] - hit[:, :1] / P[:, :1]
        both = np.hstack([score, balance])
        return np.einsum("ia,ib->iab", both, X).reshape(n, -1)

    g, S = 0.0, 0.0
    for level in range(J):
        mom = moments(level)
        g = g + mom[m == level].sum(axis=0) / n
        S = S + (P[:, [level]] * mom).T @ mom / n
    return n * g @ np.linalg.solve(S, g)


@pytest.mark.parametrize("treat, J, link", [("m", 3, "logit"), ("d", 2, "probit")])
def test_overid_equals_brute_force_continuous_updating(df, treat, J, link):
    small = df.iloc[:45]
    X = np.column_stack([np.ones(45), small.x, small.z])
    m = small[treat].to_numpy()
    res = sp.tebalance(small, treat, ["x", "z"], ps_model=link)
    start = sm.MNLogit(m, X).fit(disp=0) if J == 3 else sm.Probit(m, X).fit(disp=0)
    best = minimize(
        _brute_force_criterion,
        np.asarray(start.params).T.ravel(),
        args=(X, m, J, link),
        method="BFGS",
        options={"gtol": 1e-5},
    )
    # numerical derivatives on the brute-force side
    assert res.overid["chi2"] == pytest.approx(best.fun, rel=1e-6)
    assert res.overid["df"] == (J - 1) * 3


def test_saturated_propensity_model_balances_exactly():
    """With one binary covariate the fitted weights balance it exactly, so
    every weighted difference and the statistic are zero."""
    x = np.repeat([0, 1], [60, 40])
    d = np.r_[np.repeat([0, 1], [40, 20]), np.repeat([0, 1], [10, 30])]
    res = sp.tebalance(pd.DataFrame({"d": d, "x": x}), "d", ["x"])
    assert res.table.loc["x", "smd_weighted"] == pytest.approx(0.0, abs=1e-10)
    assert res.table.loc["x", "variance_ratio_weighted"] == pytest.approx(1, abs=1e-9)
    assert res.overid["chi2"] == pytest.approx(0.0, abs=1e-10)
    # each level stands for the whole sample
    assert res.n_weighted["weighted"].tolist() == pytest.approx([50.0, 50.0])


def test_overid_detects_an_omitted_square():
    """The index holds x squared. Left out, the weighted x is out of balance and
    the test says so; with it the model is right and the test does not reject."""
    rng = np.random.default_rng(1)
    n = 1500
    x = rng.normal(size=n)
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-(x + 0.7 * x**2 - 0.7)))).astype(int)
    frame = pd.DataFrame({"d": d, "x": x})
    wrong = sp.tebalance(frame, "d", ["x"])
    right = sp.tebalance(frame, "d", ["x", "I(x**2)"])
    assert wrong.overid["pvalue"] < 1e-6
    assert right.overid["pvalue"] > 0.05
    assert abs(wrong.table.loc["x", "smd_weighted"]) > 0.1
    assert abs(right.table.loc["x", "smd_weighted"]) < 0.05


def test_invariance_to_units_index_and_redundant_columns(df):
    base = sp.tebalance(df, "d", ["x", "z"])
    other = df.assign(x=1e6 + 1e3 * df.x, x2=2 * df.x).set_index("cl")
    moved = sp.tebalance(other, "d", ["x", "z", "x2"])
    assert moved.model_info["omitted"] == ["x2"]
    assert moved.overid["chi2"] == pytest.approx(base.overid["chi2"], rel=1e-5)
    assert moved.overid["df"] == base.overid["df"]
    assert moved.table.loc["x"].tolist() == pytest.approx(
        base.table.loc["x"].tolist(), rel=1e-6
    )
    assert list(moved.weights.index) == list(other.index)


def test_reference_level_and_missing_rows(df):
    holes = df.copy()
    holes.loc[:9, "x"] = np.nan
    res = sp.tebalance(holes, "m", ["x", "z"], reference=2, overid=False)
    assert res.model_info["n_obs"] == 290
    assert res.overid is None
    same = sp.tebalance(df.iloc[10:], "m", ["x", "z"], overid=False)
    # swapping the two levels of a comparison flips the sign
    assert res.table.loc[(0, "x"), "smd_weighted"] == pytest.approx(
        -same.table.loc[(2, "x"), "smd_weighted"], rel=1e-8
    )


def test_tebalance_errors(df):
    with pytest.raises(MethodIncompatibility, match="estimand"):
        sp.tebalance(df, "d", ["x"], estimand="ATO")
    with pytest.raises(MethodIncompatibility, match="more than two levels"):
        sp.tebalance(df, "m", ["x"], estimand="ATT")
    with pytest.raises(MethodIncompatibility, match="not covariates"):
        sp.tebalance(df, "d", ["x"], balance=["z"])
    with pytest.raises(MethodIncompatibility, match="not a level"):
        sp.tebalance(df, "d", ["x"], reference=9)
    with pytest.raises(DataInsufficient, match="1 level"):
        sp.tebalance(df[df.d == 1], "d", ["x"])
    with pytest.raises(MethodIncompatibility, match="levels"):
        sp.tebalance(df.assign(dose=df.x.round(2)), "dose", ["z"])


# --------------------------------------------------------------- matched sets


def _sets():
    return pd.DataFrame(
        {
            "d": [1, 0, 1, 1, 0, 0, 0, 1, 0],
            "x": [3.0, 1.0, 5.0, 7.0, 2.0, 4.0, 6.0, 9.0, 0.0],
            "s": ["a", "a", "b", "b", "b", "b", "b", None, None],
        }
    )


@pytest.mark.parametrize(
    "weights, expected",
    [
        ("equal", (2 + 2) / 2),
        ("treated", (1 * 2 + 2 * 2) / 3),
        ("control", (1 * 2 + 3 * 2) / 4),
        ("precision", 2.0),
    ],
)
def test_matched_set_weights_by_hand(weights, expected):
    """Set a: 3 - 1 = 2. Set b: 6 - 4 = 2, then shifted to make them differ."""
    frame = _sets()
    res = sp.matched_set_balance(frame, "d", ["x"], strata="s", set_weights=weights)
    assert res.table.loc["x", "diff_after"] == pytest.approx(expected, abs=1e-12)
    frame.loc[frame.s == "a", "x"] += [1.0, 0.0]  # set a now 3
    res = sp.matched_set_balance(frame, "d", ["x"], strata="s", set_weights=weights)
    w = {"equal": (1, 1), "treated": (1, 2), "control": (1, 3), "precision": (0.5, 1.2)}
    wa, wb = w[weights]
    assert res.table.loc["x", "diff_after"] == pytest.approx(
        (3 * wa + 2 * wb) / (wa + wb)
    )
    t, c = frame.x[frame.d == 1], frame.x[frame.d == 0]
    sd = np.sqrt((t.var() + c.var()) / 2)
    assert res.table.loc["x", "dx"] == pytest.approx(abs(t.mean() - c.mean()) / sd)
    assert res.model_info["n_unmatched"] == 2


def test_matched_set_balance_on_full_matching(df):
    """The set-weighted difference is the matched estimate of the 'effect' on
    the covariate: the ATT estimator of the same full matching."""
    fm = sp.full_match(df, y="x", treat="d", covariates=["x", "z"])
    frame = df.assign(s=np.asarray(fm.subclass, dtype=object))
    res = sp.matched_set_balance(frame, "d", ["x"], strata="s", set_weights="treated")
    assert res.table.loc["x", "diff_after"] == pytest.approx(fm.estimate, rel=1e-9)


def test_matched_set_balance_errors():
    frame = _sets()
    with pytest.raises(MethodIncompatibility, match="set_weights"):
        sp.matched_set_balance(frame, "d", ["x"], strata="s", set_weights="size")
    with pytest.raises(DataInsufficient, match="no set"):
        sp.matched_set_balance(frame.assign(s=range(9)), "d", ["x"], strata="s")
    with pytest.raises(MethodIncompatibility, match="0/1"):
        sp.matched_set_balance(frame.assign(d=frame.d + 1), "d", ["x"], strata="s")


# ------------------------------------------------- g_computation(cluster=)


def test_cluster_of_one_row_is_the_robust_standard_error(df):
    kw = dict(
        y="y", treat="d", covariates=["x", "z"], by_arm=True, se_method="analytic"
    )
    plain = sp.g_computation(df, **kw)
    single = sp.g_computation(df.assign(row=range(len(df))), cluster="row", **kw)
    assert single.se == pytest.approx(plain.se, rel=1e-12)
    # every row twice: the clustered error of the doubled file is the plain one
    twice = pd.concat([df.assign(row=range(len(df)))] * 2, ignore_index=True)
    doubled = sp.g_computation(twice, cluster="row", **kw)
    assert doubled.estimate == pytest.approx(plain.estimate, rel=1e-10)
    assert doubled.se == pytest.approx(plain.se, rel=1e-10)
    assert doubled.model_info["n_clusters"] == len(df)


def test_cluster_bootstrap_resamples_whole_clusters():
    """Identical rows within clusters: the row bootstrap would halve the error."""
    rng = np.random.default_rng(5)
    g = 120
    base = pd.DataFrame({"d": rng.integers(0, 2, g), "x": rng.normal(size=g)})
    base["y"] = base.d + base.x + rng.normal(size=g)
    frame = pd.concat([base.assign(cl=range(g))] * 4, ignore_index=True)
    kw = dict(y="y", treat="d", covariates=["x"], cluster="cl")
    boot = sp.g_computation(frame, n_boot=400, seed=1, **kw)
    exact = sp.g_computation(frame, by_arm=True, se_method="analytic", **kw)
    # 400 replications: Monte Carlo error of a standard deviation 3.5%
    assert boot.se == pytest.approx(exact.se, rel=0.15)
    armwise = sp.g_computation(frame, by_arm=True, n_boot=400, seed=1, **kw)
    assert armwise.se == pytest.approx(exact.se, rel=0.15)


def test_cluster_needs_two_groups(df):
    with pytest.raises(DataInsufficient, match="two clusters"):
        sp.g_computation(df.assign(cl=1), "y", "d", ["x"], n_boot=5, cluster="cl")
