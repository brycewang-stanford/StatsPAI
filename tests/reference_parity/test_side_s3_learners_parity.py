"""Stata side of ``sp.knn``, ``sp.tree``, ``sp.random_forest``,
``sp.mccrary_test`` and ``sp.ordinal_gof``, first compared with R.

Reference: ``discrim knn`` of Stata 18; ``crtrees`` and ``rforest`` (Stata
Journal, SSC); ``lddtest`` (SSC), which wraps McCrary's own ``DCdensity``;
``ologitgof`` (Stata Journal st0491).
``_fixtures/_generate_side_s3_learners.do`` writes the fixture.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s3_learners_Stata.csv", index_col="key")["value"]
X = ["a", "b", "c"]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "ml_R_data.csv")


def column(key):
    return np.array([S[f"{key}.{i}"] for i in range(1, 201)])


def seq(key):
    """Leaves and resubstitution error of the pruned trees, smallest first."""
    s = S[S.index.str.startswith(f"{key}.seq.")]
    return s.to_numpy().reshape(-1, 2)


def close(ours, ref, rtol=1e-6, atol=1e-8):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("outcome, stata", [("g", "gg"), ("k", "k")])
@pytest.mark.parametrize("scale", [False, True])
def test_knn_matches_discrim_knn(data, scale, outcome, stata):
    """With prior(proportional) the posterior is the share of the votes."""
    key = f"knn.{'scaled' if scale else 'raw'}.{stata}"
    fit = sp.knn(data, outcome, X, task="classification", k=7, scale=scale, loo=True)
    prob = fit.predict(data, type="prob").to_numpy()
    for j in range(prob.shape[1]):
        close(prob[:, j], column(f"{key}.p{j + 1}"))
    if outcome == "k":  # an odd k has no ties between two classes
        close(fit.cv["cv_error"].iloc[0], S[f"{key}.loo"])


@pytest.mark.parametrize("outcome, stata", [("g", "gg"), ("k", "k")])
def test_knn_leave_one_out_votes_match_discrim_knn(data, outcome, stata):
    """Leaving a row out, Stata keeps the priors of the full sample but divides
    the votes by the class sizes that are left, so those of the row's own class
    count n / (n - 1)."""
    for i in range(0, 200, 10):
        rest = data.drop(index=i)
        fit = sp.knn(rest, outcome, X, task="classification", k=7, scale=False)
        votes = fit.predict(data.iloc[[i]], type="prob").iloc[0]
        own = data[outcome].iloc[i]
        n = (data[outcome] == own).sum()
        votes[own] *= n / (n - 1)
        ref = [S[f"knn.raw.{stata}.l{j + 1}.{i + 1}"] for j in range(len(votes))]
        close(votes / votes.sum(), ref)


@pytest.mark.parametrize("leaf", [10, 20])
def test_tree_matches_crtrees(data, leaf):
    """``stop(#)`` of crtrees is the smallest leaf."""
    fit = sp.tree(data, "y", X, cp=0, min_split=2, min_leaf=leaf, n_folds=0)
    ref, table = seq(f"tree.y{leaf}"), fit.cp_table
    close(table["n_splits"] + 1, ref[:, 0])
    close(table["rel_error"], ref[:, 1] / ref[0, 1])
    close(fit.predict(data), column(f"tree.y{leaf}.p"))


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_classification_tree_matches_crtrees(data, criterion):
    """crtrees keeps, at the end of its sequence, larger trees that classify no
    better; ours starts from the smallest tree with the least error."""
    fit = sp.tree(
        data,
        "k",
        X,
        task="classification",
        criterion="information" if criterion == "entropy" else "gini",
        cp=0,
        min_split=2,
        min_leaf=20,
        n_folds=0,
    )
    ref = seq(f"tree.k{criterion}")
    ref = ref[np.r_[True, np.diff(ref[:, 1]) < 0]]
    close(fit.cp_table["n_splits"] + 1, ref[:, 0])
    close(fit.cp_table["rel_error"], ref[:, 1] / ref[0, 1])


def test_random_forest_of_one_tree_matches_crtrees():
    """No resampling and all variables at every split, so nothing is random.

    Below the root crtrees cuts halfway between the largest value on the left
    and the next value of the whole sample, randomForest and we halfway to the
    next value in the node. That moves no training row; new
    points in between are left out, after the rule has been checked."""
    d = pd.read_csv(FIX / "side_s3_forest_data.csv")
    fit = sp.random_forest(
        d.iloc[:200],
        "y",
        ["x1", "x2", "x3"],
        n_trees=1,
        replace=False,
        sample_size=1.0,
        max_features=3,
        min_node=39,
        importance=False,
        seed=0,
    )
    tree = S[S.index.str.startswith("rf.one.tree.")].to_numpy().reshape(-1, 4)
    train = np.arange(300) < 200
    rows = {1: np.ones(300, bool)}
    between = np.zeros(300, bool)
    for node, child, j, cut in tree[tree[:, 1] > 0]:
        v, inside = d[f"x{j:.0f}"].to_numpy(), rows[int(node)]
        low = v[train & inside & (v <= cut)].max()
        close(cut, (low + v[:200][v[:200] > low].min()) / 2)
        middle = (low + v[train & inside & (v > cut)].min()) / 2
        between |= inside & (v > cut) & (v <= middle)
        rows[int(child)] = inside & (v <= cut)
        rows[int(child) + 1] = inside & (v > cut)
    ref = np.array([S[f"rf.one.p.{i}"] for i in range(1, 301)])
    ours = fit.predict(d).to_numpy()
    assert not between[:200].any() and (~between[200:]).sum() >= 70
    close(ours[~between], ref[~between])


@pytest.mark.parametrize("outcome", ["reg", "class"])
@pytest.mark.parametrize("mtry", [1, 2])
def test_random_forest_out_of_bag_error_matches_rforest(data, outcome, mtry):
    """Eight forests of 1000 trees on each side. For a regression rforest
    returns the mean absolute error, whatever its help says."""
    y, task = ("y", "regression") if outcome == "reg" else ("k", "classification")
    ref = np.array([S[f"rf.oob.{outcome}{mtry}.{s}"] for s in range(1, 9)])
    ours = []
    for s in range(8):
        fit = sp.random_forest(
            data, y, X, task=task, n_trees=1000, max_features=mtry, min_node=1, seed=s,
            importance=False,
        )  # fmt: skip
        if outcome == "reg":
            ours.append((fit.oob_prediction - data["y"]).abs().mean())
        else:
            ours.append(fit.oob_error)
    assert abs(stats.ttest_ind(ours, ref).statistic) < 4.1  # t(14), 0.1% level


@pytest.mark.parametrize(
    "key, file, x, kw",
    [
        ("zero", "rd_iv_density", "x", {"c": 0}),
        ("fixed", "rd_iv_density", "x", {"c": 0.5, "bw": 0.4, "bin_width": 0.05}),
        ("senate", "rdsenate", "margin", {"c": 0}),
    ],
)
def test_mccrary_matches_lddtest(key, file, x, kw):
    res = sp.mccrary_test(pd.read_csv(FIX / f"{file}.csv"), x=x, **kw)
    info = res.model_info
    ours = [res.estimate, res.se, info["bandwidth"], info["bin_width"]]
    close(ours, [S[f"mc.{key}.{s}"] for s in ("theta", "se", "bandwidth", "binsize")])


@pytest.fixture(scope="module")
def ordinal():
    d = pd.read_csv(FIX / "b7_discrete.csv")
    d["c3"] = d["g"] % 3
    return d


TESTS = {
    "hosmer": ("chi2_HL", "df_HL", "P_HL"),
    "lipsitz": ("chi2_L", "df_L", "P_L"),
    "pulkstenis_chi2": ("chi2_PR", "df_PR", "P_chi2"),
    "pulkstenis_deviance": ("D2", "df_PR", "P_D2"),
}


@pytest.mark.parametrize(
    "key, groups", [("b10", 10), ("b5", 5), ("b7", 7), ("b14", 14), ("c10", 10)]
)
def test_ordinal_gof_matches_ologitgof(ordinal, key, groups):
    factor = key == "c10"
    fit = sp.ologit("o ~ x1 + x2 + b" + (" + C(c3)" if factor else ""), data=ordinal)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.ordinal_gof(
            fit,
            categorical=["b", "c3"] if factor else "b",
            data=ordinal,
            groups=groups,
            # the number of variables, as in R; our default is the 3 indicators
            n_terms=2 if factor else None,
        )
    for test, names in TESTS.items():
        ours = [out[test][q] for q in ("statistic", "df", "pvalue")]
        close(ours, [S[f"gof.{key}.{s}"] for s in names])


def test_ologitgof_cuts_groups_at_an_order_statistic(ordinal):
    """With 700 rows in 6 groups Stata cuts at the score of rank ceil(n j / 6);
    ours, as R's quantile(), interpolates and puts one row on the other side."""
    fit = sp.ologit("o ~ x1 + x2 + b", data=ordinal)
    ours = sp.ordinal_gof(fit, "hosmer", groups=6)["hosmer"]
    cut = ordinal[["x1", "x2", "b"]].to_numpy() @ fit.params[["x1", "x2", "b"]]
    points = fit.params.iloc[-3:].to_numpy()
    cum = 1 / (1 + np.exp(-(points[None, :] - cut[:, None])))
    prob = np.diff(np.c_[np.zeros(len(cut)), cum, np.ones(len(cut))], axis=1)
    score = prob @ np.arange(1, 5)
    ranks = [int(np.ceil(len(cut) * j / 6)) for j in range(1, 6)]

    def statistic(edges):
        group = np.searchsorted(edges, score, side="left")
        seen = pd.get_dummies(ordinal["o"]).groupby(group).sum().to_numpy()
        want = pd.DataFrame(prob).groupby(group).sum().to_numpy()
        return ((seen - want) ** 2 / want).sum()

    close(statistic(np.sort(score)[np.array(ranks) - 1]), S["gof.b6.chi2_HL"])
    close(statistic(np.quantile(score, np.arange(1, 6) / 6)), ours["statistic"])
