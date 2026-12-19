"""CATE post-estimation tools against R, on the same CSV bytes.

``_fixtures/cate_tools_data.csv`` is read by both sides; the R numbers are
frozen in ``_fixtures/cate_tools_R.json`` (``_generate_cate_tools_R.R``;
maq 0.6.1, glmnet 4.1.10, sandwich 3.1.1, R 4.5.2).

======================  ====================================================
``sp.policy_targeting``  ``maq::maq`` with one arm and unit cost: the gain
                         and the allocation at a spend of ``budget / n``
``sp.cate_summary``      ``mean``, ``sd``, ``quantile(type = 7)``, ``IQR``
``sp.cate_by_group``     ``cut()`` at type-7 quantiles (right-closed, lowest
                         included), group mean and ``sd / sqrt(n)``
``sp.cluster_cate``      ``stats::kmeans(nstart = 10)`` and the Welch
                         ``t.test`` in each cluster
``sp.focal_cate``        ridge logit (``glmnet``, ``lambda = 1 / n``),
                         ``lm`` per arm, ``lm`` of the AIPW score on the
                         covariates, ``sandwich::vcovHC(type = "HC1")``
======================  ====================================================

No R package implements the cluster or the functional estimator as such:
those two rows compare the published construction assembled from R's
reference routines, which is what the functions compute.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_DIR = pathlib.Path(__file__).parent / "_fixtures"

# Sums and means of 600 numbers of order one: the floating-point floor.
TOL = 1e-12


@pytest.fixture(scope="module")
def ref():
    return json.loads((_DIR / "cate_tools_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    # No comparison below is bitwise, so a last-digit difference between CSV
    # parsers is inside every tolerance.
    return pd.read_csv(_DIR / "cate_tools_data.csv")


def test_policy_targeting_matches_maq(ref, data):
    tau = data.tau.to_numpy()
    n = len(tau)
    r = ref["targeting"]
    for case in r["cases"]:
        out = sp.policy_targeting(tau, budget=case["budget"])
        # maq's gain is a mean of the selected scores; ours is their sum.
        assert out["expected_gain"] == pytest.approx(case["gain"], rel=TOL)
        assert out["policy"].tolist() == case["policy"]
        assert case["max_fraction"] < 1e-9
        assert out["expected_gain_treat_all"] == pytest.approx(r["sum_all"], rel=TOL)
        assert out["expected_gain_random"] == pytest.approx(
            case["budget"] * r["mean_all"], rel=TOL
        )
    # A budget above the number of positive effects: maq's path stops at the
    # last unit with a positive reward, which is the min_effect = 0 guard.
    full = sp.policy_targeting(tau, budget=n)
    assert full["n_treated"] == r["n_positive"] < n
    # frac= is the same rule at floor(frac * n) units.
    assert (
        sp.policy_targeting(tau, frac=0.3)["policy"].tolist() == r["cases"][2]["policy"]
    )


def test_cate_summary_matches_r_descriptives(ref, data):
    tab = sp.cate_summary(data.tau.to_numpy())["CATE"]
    r = ref["summary"]
    rows = {
        "Mean": "mean",
        "Std. Dev.": "sd",
        "Min": "min",
        "Q25": "q25",
        "Median": "median",
        "Q75": "q75",
        "Max": "max",
        "Frac. Positive": "frac_positive",
        "IQR": "iqr",
        "N": "n",
    }
    assert list(tab.index) == list(rows)
    for ours, theirs in rows.items():
        assert tab[ours] == pytest.approx(r[theirs], rel=TOL), ours


@pytest.mark.parametrize(
    "key, by, n_groups", [("cate4", "cate", 4), ("x1_5", "x1", 5), ("g", "g", 4)]
)
def test_cate_by_group_matches_r_group_means(ref, data, key, by, n_groups):
    tab = sp.cate_by_group(data.tau.to_numpy(), data, by=by, n_groups=n_groups)
    r = ref["by_group"][key]
    assert len(tab) == len(r)
    assert tab["n"].tolist() == [g["n"] for g in r]
    for col, name in (
        ("mean_cate", "mean"),
        ("se", "se"),
        ("ci_lower", "lo"),
        ("ci_upper", "hi"),
    ):
        np.testing.assert_allclose(tab[col], [g[name] for g in r], rtol=TOL, atol=TOL)


def test_cluster_cate_matches_kmeans_and_welch(ref, data):
    fit = sp.cluster_cate(
        data, y="yc", treat="d", covariates=["c1", "c2"], n_clusters=3, seed=0
    )
    tab = fit.cluster_table
    # K-means labels are arbitrary on both sides: order the clusters by the
    # mean of c1, as the R fixture does. The three clusters are 6 units apart
    # with a spread of 0.7, so the partition is the same one.
    centre = data.groupby(_labels(data, tab))["c1"].mean().sort_values()
    tab = tab.set_index("cluster").loc[centre.index]
    r = ref["cluster"]
    assert tab["n"].tolist() == [c["n"] for c in r]
    np.testing.assert_allclose(centre, [c["centre_c1"] for c in r], rtol=1e-10)
    for col, name in (
        ("cate", "cate"),
        ("se", "se"),
        ("ci_low", "lo"),
        ("ci_high", "hi"),
    ):
        np.testing.assert_allclose(tab[col], [c[name] for c in r], rtol=1e-11)


def _labels(data, tab):
    """Cluster label of each row, recovered from the table's cluster sizes
    by nearest reported centre (the clusters do not overlap)."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=3, random_state=0, n_init=10)
    labels = km.fit(data[["c1", "c2"]].to_numpy(float)).labels_
    assert np.bincount(labels).tolist() == tab.sort_values("cluster")["n"].tolist()
    return labels


def test_focal_cate_matches_r_doubly_robust_construction(ref, data):
    r = ref["focal"]
    new = pd.DataFrame(r["newx"])
    fit = sp.focal_cate(
        data, y_columns=["y", "y2"], treat="d", covariates=["x1", "x2"], test_data=new
    )
    assert r["clipped"] == 0
    for j, name in enumerate(("y", "y2")):
        # The propensity is scikit-learn's L-BFGS ridge logit, stopped at a
        # gradient of 1e-4 (fitted values off by 1e-4 relative); glmnet is
        # run to 1e-16. The effect and its standard error inherit that
        # stopping error (observed 1.2e-5 and 9e-5 relative) and nothing
        # else differs: solved to convergence the same call agrees to
        # rounding (next test). Where L-BFGS stops depends on the BLAS, so
        # the bounds leave a factor of ten.
        np.testing.assert_allclose(fit.cate_grid[:, j], r[name]["cate"], rtol=1e-4)
        np.testing.assert_allclose(fit.se_grid[:, j], r[name]["se"], rtol=1e-3)


def test_focal_cate_gap_is_the_propensity_stopping_rule(ref, data, monkeypatch):
    """The same call with the propensity logit solved to convergence.

    Only the optimiser's stopping tolerance is changed (scikit-learn's default
    is 1e-4 on the gradient); the estimator then agrees with the R
    construction to rounding, which locates the gap of the test above.
    """
    import sklearn.linear_model as lm

    class Converged(lm.LogisticRegression):
        def __init__(self, max_iter=1000):
            super().__init__(max_iter=100000, tol=1e-13)

    monkeypatch.setattr(lm, "LogisticRegression", Converged)
    r = ref["focal"]
    fit = sp.focal_cate(
        data,
        y_columns=["y", "y2"],
        treat="d",
        covariates=["x1", "x2"],
        test_data=pd.DataFrame(r["newx"]),
    )
    for j, name in enumerate(("y", "y2")):
        # glmnet's coordinate descent at thresh = 1e-16 and L-BFGS at 1e-13
        # solve the same ridge logit to about 1e-11 in the fitted values.
        np.testing.assert_allclose(fit.cate_grid[:, j], r[name]["cate"], rtol=1e-8)
        np.testing.assert_allclose(fit.se_grid[:, j], r[name]["se"], rtol=1e-8)
