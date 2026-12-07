"""Round-2 textbook items (ISLP, Bekes-Kezdi, Cameron-Trivedi, Imai): lowess,
k-means, hierarchical clustering, discriminant analysis, PLS and
cross-validated regression error.

The Stata / R parity numbers are in
``tests/reference_parity/test_book_dec05r2_learn_parity.py``; this file
holds identities, edge cases and the Stata examples small enough to type.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceFailure, MethodIncompatibility

from ._book_dec05r2_learn_data import frame


# ---------------------------------------------------------------- lowess
def _flat_window_data() -> pd.DataFrame:
    # Stata: clear; set obs 12; gen x = cond(_n<=6, 1, _n);
    #        gen y = _n^1.5 + mod(_n,3)
    n = np.arange(1, 13)
    return pd.DataFrame({"x": np.where(n <= 6, 1.0, n), "y": n**1.5 + n % 3})


def test_lowess_flat_window_mean_matches_stata():
    # lowess y x, nograph bwidth(0.3) mean gen(s2)
    res = sp.lowess(_flat_window_data(), "y", "x", bwidth=0.3, mean=True)
    np.testing.assert_allclose(
        res.fitted.to_numpy()[[0, 5, 6, 11]],
        [3.41421356237309, 13.9386391721743, 22.0560693549706, 41.5692193815698],
        atol=1e-12,  # Stata %21.15g
    )


def test_lowess_flat_window_line_warns_and_uses_window_mean():
    d = _flat_window_data()
    with pytest.warns(UserWarning, match="5 local fits"):
        res = sp.lowess(d, "y", "x", bwidth=0.3)
    # lowess y x, nograph bwidth(0.3) gen(s1): rows 6-8 (rows 1-5 are
    # missing in Stata, whose regression has no slope there)
    np.testing.assert_allclose(
        res.fitted.to_numpy()[5:8],
        [13.938639172099, 19.5202591823291, 24.6274169978957],
        atol=1e-11,
    )
    # first row: window {1, 2}, both x = 1 -> mean of y1, y2
    assert res.fitted.iloc[0] == pytest.approx((d.y[0] + d.y[1]) / 2, abs=1e-14)


def test_lowess_reproduces_a_line_exactly():
    df = pd.DataFrame({"x": np.linspace(0, 1, 25)})
    df["y"] = 3 - 2 * df["x"]
    for conv in ("stata", "r"):
        res = sp.lowess(df, "y", "x", convention=conv)
        np.testing.assert_allclose(res.fitted, df["y"], atol=1e-12)  # local lines


def test_lowess_knn_running_mean_is_a_centred_window_mean():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": np.sort(rng.uniform(size=41)), "y": rng.normal(size=41)})
    k = 3  # neighbours a side: bwidth = (2k + 1) / N
    res = sp.lowess(df, "y", "x", bwidth=(2 * k + 1) / 41, mean=True, noweight=True)
    i = 20
    assert res.fitted.iloc[i] == pytest.approx(
        df.y.iloc[i - k : i + k + 1].mean(), abs=1e-14
    )


def test_lowess_options_are_checked():
    d = frame("LOWESS")
    with pytest.raises(MethodIncompatibility, match="options of Stata"):
        sp.lowess(d, "y2", "x2", convention="r", mean=True)
    with pytest.raises(MethodIncompatibility, match="belong to R"):
        sp.lowess(d, "y2", "x2", delta=0.1)
    with pytest.raises(MethodIncompatibility, match="bwidth"):
        sp.lowess(d, "y2", "x2", bwidth=1.5)
    with pytest.raises(MethodIncompatibility, match="convention"):
        sp.lowess(d, "y2", "x2", convention="sas")


def test_lowess_drops_missing_rows_and_keeps_the_index():
    d = frame("LOWESS")
    d.loc[3, "y2"] = np.nan
    res = sp.lowess(d, "y2", "x2")
    assert res.n_obs == 29 and 3 not in res.fitted.index
    np.testing.assert_allclose(res.residuals() + res.fitted, d.y2.dropna(), atol=1e-14)


# ---------------------------------------------------------------- k-means
def test_kmeans_sums_of_squares_identity_and_predict():
    d = frame("CLUSTER")
    res = sp.kmeans(d, 3, start="krandom", n_init=5, seed=3)
    assert res.totss == pytest.approx(res.tot_withinss + res.betweenss, rel=1e-12)
    x = d.to_numpy()
    assert res.totss == pytest.approx(((x - x.mean(0)) ** 2).sum(), rel=1e-12)
    # converged Lloyd: every row is at its closest centre
    assert (res.predict(d) == res.labels).all()
    assert int(res.sizes.sum()) == 40


def test_kmeans_tie_goes_to_lowest_numbered_group():
    # x = 2 is equidistant from the starting centres 1 and 3 (Stata: the
    # lowest-numbered group); then the centres are 1 and 4 and nobody moves
    df = pd.DataFrame({"a": [0.0, 2.0, 4.0]})
    res = sp.kmeans(df, 2, start=np.array([[1.0], [3.0]]))
    assert res.labels.tolist() == [1, 1, 2]
    np.testing.assert_allclose(res.centers["a"], [1.0, 4.0], atol=1e-15)


def test_kmeans_edge_cases():
    df = pd.DataFrame({"a": [0.0, 0.0, 0.0, 10.0]})
    with pytest.raises(ConvergenceFailure, match="lost all their observations"):
        sp.kmeans(df, 2, start=np.array([[5.0], [100.0]]))
    with pytest.raises(MethodIncompatibility, match="n_init > 1"):
        sp.kmeans(df, 2, start="firstk", n_init=3)
    with pytest.raises(MethodIncompatibility, match="unknown start"):
        sp.kmeans(df, 2, start="kmeans++")
    with pytest.raises(MethodIncompatibility, match="shape"):
        sp.kmeans(df, 2, start=np.zeros((3, 1)))


# ---------------------------------------------------------------- hclust
def test_hclust_two_obvious_groups_and_cut_rules():
    df = pd.DataFrame({"a": [0.0, 0.1, 0.25, 9.0, 9.2]})
    res = sp.hclust(df, method="single")
    assert res.cut(2).tolist() == [1, 1, 1, 2, 2]
    # single linkage heights are the minimum spanning tree edges
    np.testing.assert_allclose(sorted(res.height), [0.1, 0.15, 0.2, 8.75], atol=1e-12)
    assert res.cut(h=0.12).tolist() == [1, 1, 2, 3, 4]
    with pytest.raises(MethodIncompatibility, match="exactly one"):
        res.cut(2, h=1.0)


def test_hclust_rejects_unknown_options():
    df = pd.DataFrame({"a": [0.0, 1.0, 3.0]})
    with pytest.raises(MethodIncompatibility, match="unknown method"):
        sp.hclust(df, method="ward")
    with pytest.raises(MethodIncompatibility, match="unknown metric"):
        sp.hclust(df, metric="cosine")


# ---------------------------------------------------------------- discrim
def test_lda_posterior_is_bayes_rule_with_pooled_normal_densities():
    from scipy.stats import multivariate_normal

    d = frame("DISCRIM")
    xs = ["x1", "x2", "x3"]
    res = sp.discrim(d, "g", xs)
    S = res.covariance.to_numpy()
    dens = np.column_stack(
        [
            res.priors[g] * multivariate_normal(res.means.loc[g], S).pdf(d[xs])
            for g in res.groups
        ]
    )
    np.testing.assert_allclose(
        res.posterior, dens / dens.sum(1, keepdims=True), atol=1e-12
    )
    # pooled covariance: within SSCP / (n - G)
    centred = d[xs] - res.means.loc[d.g].to_numpy()
    np.testing.assert_allclose(S, centred.T @ centred / (90 - 3), atol=1e-12)
    assert res.confusion.to_numpy().sum() == 90


def test_discrim_variance_ml_matches_sklearn_19_denominators():
    d = frame("DISCRIM")
    xs = ["x1", "x2", "x3"]
    ub = sp.discrim(d, "g", xs, method="qda")
    ml = sp.discrim(d, "g", xs, method="qda", variance="ml")
    n1 = int(ub.counts[1])
    np.testing.assert_allclose(
        ml.group_covariances[1], ub.group_covariances[1] * (n1 - 1) / n1, atol=1e-13
    )


def test_knn_posterior_formula_and_ties_rules():
    # group 1 at 0, 1; group 2 at 3, 4, 10. Query 2: neighbours at distance 1
    # are rows 1 (x=1) and 3 (x=3) -> tie at k = 2 between groups.
    df = pd.DataFrame({"g": [1, 1, 2, 2, 2], "x": [0.0, 1.0, 3.0, 4.0, 10.0]})
    res = sp.discrim(df, "g", ["x"], method="knn", k=2, priors="equal")
    new = pd.DataFrame({"x": [2.0, 0.2]})
    post = res.predict(new, type="posterior")
    # q_g k_g / n_g normalised: (0.5 * 1/2, 0.5 * 1/3) -> (0.6, 0.4)
    np.testing.assert_allclose(post.iloc[0], [0.6, 0.4], atol=1e-14)
    prop = sp.discrim(df, "g", ["x"], method="knn", k=2)
    with pytest.warns(UserWarning, match="tied"):
        cls = prop.predict(new)
    assert pd.isna(cls.iloc[0]) and cls.iloc[1] == 1
    first = sp.discrim(df, "g", ["x"], method="knn", k=2, ties="first")
    assert first.predict(new).iloc[0] == 1


def test_discrim_input_checks():
    d = frame("DISCRIM")
    with pytest.raises(MethodIncompatibility, match="needs a positive whole k"):
        sp.discrim(d, "g", ["x1"], method="knn")
    with pytest.raises(MethodIncompatibility, match="applies to method='knn'"):
        sp.discrim(d, "g", ["x1"], k=3)
    with pytest.raises(MethodIncompatibility, match="sum to one"):
        sp.discrim(d, "g", ["x1"], priors=[0.5, 0.5, 0.5])
    with pytest.raises(MethodIncompatibility, match="unknown method"):
        sp.discrim(d, "g", ["x1"], method="svm")


# ---------------------------------------------------------------- pls
def test_pls_with_all_components_is_ols_and_sklearn_agrees():
    d = frame("PLS")
    xs = list("abcde")
    res = sp.pls(d, "y", xs)
    ols = np.linalg.lstsq(np.c_[np.ones(len(d)), d[xs]], d["y"], rcond=None)[0]
    np.testing.assert_allclose(res.coefficients.iloc[:, -1], ols[1:], atol=1e-10)
    assert res.intercept.iloc[-1] == pytest.approx(ols[0], abs=1e-10)
    pred = res.predict(d, n_components=2)
    manual = d[xs].to_numpy() @ res.coefficients["2 comps"].to_numpy()
    np.testing.assert_allclose(pred, manual + res.intercept["2 comps"], atol=1e-12)


def test_pls_input_checks():
    d = frame("PLS")
    with pytest.raises(MethodIncompatibility, match="n_components"):
        sp.pls(d, "y", list("abcde"), 6)
    with pytest.raises(MethodIncompatibility, match="not both"):
        sp.pls(d, "y", list("abc"), 2, foldid="fold", n_folds=5)
    const = d.assign(k=1.0)
    with pytest.raises(MethodIncompatibility, match="does not vary"):
        sp.pls(const, "y", ["a", "k"], 1)


# ---------------------------------------------------------------- cv_error
def test_cv_error_loo_shortcut_equals_refitting():
    d = frame("CV")
    short = sp.cv_error("y ~ x + C(g)", d)
    refit = sp.cv_error("y ~ x + C(g)", d, foldid=np.arange(len(d)))
    assert short.mse == pytest.approx(refit.mse, rel=1e-10)
    assert short.mse_adjusted == pytest.approx(refit.mse_adjusted, rel=1e-10)
    np.testing.assert_allclose(short.predictions, refit.predictions, atol=1e-9)


def test_cv_error_folds_and_errors():
    d = frame("CV")
    k = sp.cv_error("y ~ x", d, folds=5, seed=2)
    assert k.n_folds == 5 and int(k.folds["n"].sum()) == len(d)
    weighted = float((k.folds["n"] * k.folds["mse"]).sum() / len(d))
    assert k.mse == pytest.approx(weighted, rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="folds="):
        sp.cv_error("y ~ x", d, folds=1)
    with pytest.raises(MethodIncompatibility, match="single fold"):
        sp.cv_error("y ~ x", d, foldid=np.zeros(len(d)))


def test_cv_error_does_not_count_as_a_specification_search():
    d = frame("CV")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.cv_error("y ~ poly(x, 2)", d, folds=10, seed=0)
