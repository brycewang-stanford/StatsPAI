"""Multivariate tools against R 4.5.2 and Stata 18 on the same bytes.

``sp.pseudo_observations``, ``sp.hclust``, ``sp.kmeans``, ``sp.discrim``,
``sp.factor`` and ``sp.pca``, each against the implementation its docstring
names. Frozen references:

* ``_fixtures/pc_regression_R.json`` from ``_generate_pc_regression_R.R``
  (``copula::pobs``, ``stats::hclust`` / ``cutree`` / ``kmeans`` /
  ``factanal`` / ``prcomp``, ``MASS::lda`` / ``qda``, ``e1071::naiveBayes``);
* ``_fixtures/pc_regression_Stata.csv`` from
  ``_generate_pc_regression_Stata.do`` (``cluster kmeans``, ``discrim lda`` /
  ``qda`` / ``knn``, ``factor``, ``pca``).

The data are ``_fixtures/pc_regression_{pobs,cluster,discrim,knn,factor}.csv``
(``_generate_pc_regression_data.py``).

Tolerances
----------
Everything here is closed form (ranks, distances, one eigen-decomposition,
Gaussian densities), so the references agree to a few units in the last
place; ``CLOSED`` = 1e-12 leaves room for another BLAS. The two iterative
methods are the exception and are discussed where they are tested:
maximum-likelihood factor analysis (1e-6 on loadings near 0.5: three
optimisers stopping where their own derivatives vanish) and iterated
principal factors (Stata stops early).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
CLOSED = 1e-12


def _data(name: str) -> pd.DataFrame:
    return pd.read_csv(FIX / f"pc_regression_{name}.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def R():
    return json.loads((FIX / "pc_regression_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def S():
    table = pd.read_csv(
        FIX / "pc_regression_Stata.csv",
        skipinitialspace=True,
        na_values=".",
        float_precision="round_trip",
    )
    return dict(zip(table["key"], table["value"]))


def _vec(S, key, n):
    return np.array([S[f"{key}.{i}"] for i in range(1, n + 1)])


def _mat(S, key, rows, cols):
    return np.array(
        [[S[f"{key}.{i}.{j}"] for j in range(1, cols + 1)] for i in range(1, rows + 1)]
    )


# ------------------------------------------------------ pseudo-observations
@pytest.mark.parametrize("ties", ["average", "max", "min", "first"])
def test_pseudo_observations_match_copula_pobs(R, ties):
    # copula::pobs(x, ties.method = ties): rank / (n + 1), column by column.
    # Column b is rounded to one decimal and c is a count, so every rule
    # for ties is exercised. Ranks over 61 are exact in binary up to one
    # rounding of the division.
    got = sp.pseudo_observations(_data("pobs"), ties=ties).to_numpy()
    np.testing.assert_allclose(got, np.array(R["pobs"][ties]), rtol=1e-15, atol=0)


# ------------------------------------------------------------------ hclust
HCLUST = [
    "complete|euclidean",
    "single|euclidean",
    "average|euclidean",
    "mcquitty|euclidean",
    "ward.D2|euclidean",
    "ward.D|sqeuclidean",
    "centroid|sqeuclidean",
    "median|sqeuclidean",
    "average|manhattan",
    "complete|maximum",
    "single|manhattan",
    "ward.D2|maximum",
]


@pytest.mark.parametrize("case", HCLUST)
def test_hclust_matches_r_hclust(R, case):
    # hclust(dist(d, metric), method): all 39 heights, the merge matrix in
    # R's signed coding, and cutree(k = 4), cutree(k = 7), cutree(h = median
    # height). "sqeuclidean" is dist(d)^2, the input R's centroid, median
    # and ward.D expect.
    method, metric = case.split("|")
    ref = R["hclust"][case]
    res = sp.hclust(_data("cluster"), method=method, metric=metric)
    np.testing.assert_allclose(res.height.to_numpy(), ref["height"], rtol=CLOSED)
    assert res.merge.to_numpy().tolist() == ref["merge"]
    assert res.cut(4).tolist() == ref["cut4"]
    assert res.cut(7).tolist() == ref["cut7"]
    if ref["cut_h"] is not None:
        assert res.cut(h=ref["h"]).tolist() == ref["cut_h"]
    else:
        # centroid and median trees are not monotone; R's cutree(h = )
        # refuses them, and so does sp
        assert method in ("centroid", "median")
        assert np.any(np.diff(res.height.to_numpy()) < 0)
        with pytest.raises(sp.exceptions.MethodIncompatibility):
            res.cut(h=ref["h"])


# ------------------------------------------------------------------ kmeans
@pytest.mark.parametrize("case", ["first3", "given4", "last5"])
def test_kmeans_matches_r_lloyd(R, case):
    # kmeans(d, centers = d[rows, ], algorithm = "Lloyd", iter.max = 100)
    ref = R["kmeans"][case]
    d = _data("cluster")
    rows = [r - 1 for r in ref["rows"]]
    res = sp.kmeans(d, len(rows), start=d.iloc[rows])
    assert res.labels.tolist() == ref["cluster"]
    np.testing.assert_allclose(res.centers.to_numpy(), ref["centers"], rtol=CLOSED)
    np.testing.assert_allclose(res.withinss.to_numpy(), ref["withinss"], rtol=CLOSED)
    assert res.sizes.tolist() == ref["size"]
    assert res.tot_withinss == pytest.approx(ref["tot_withinss"], rel=CLOSED)
    assert res.betweenss == pytest.approx(ref["betweenss"], rel=CLOSED)
    assert res.totss == pytest.approx(ref["totss"], rel=CLOSED)


@pytest.mark.parametrize("start", ["firstk", "lastk", "everykth", "segments"])
@pytest.mark.parametrize("k", [3, 4])
def test_kmeans_matches_stata_starting_rules(S, start, k):
    # cluster kmeans a b c, k(k) start(start): the group of every row. A
    # partition is an exact object; the group numbers follow the starting
    # centres in both programs.
    res = sp.kmeans(_data("cluster"), k, start=start)
    assert res.labels.tolist() == _vec(S, f"kmeans.{start}.{k}", 40).tolist()


def test_kmeans_firstk_is_the_same_fit_in_r_and_stata(R, S):
    # the first k rows as centres is R's centers = d[1:3, ] and Stata's
    # start(firstk); Stata's measure(L2squared) gives the same partition
    stata = _vec(S, "kmeans.firstk.3", 40).tolist()
    assert stata == R["kmeans"]["first3"]["cluster"]
    assert stata == _vec(S, "kmeans.firstk_L2squared.3", 40).tolist()
    assert sp.kmeans(_data("cluster"), 3, start="firstk").labels.tolist() == stata


# ----------------------------------------------------------------- discrim
X3 = ["x1", "x2", "x3"]
G3 = [1, 2, 3]


def _stata_post(S, key, what, groups, n):
    return np.column_stack([_vec(S, f"discrim.{key}.{what}{g}", n) for g in groups])


def test_lda_matches_mass_and_stata(R, S):
    d = _data("discrim")
    ref = R["discrim"]
    res = sp.discrim(d, "g", X3, method="lda")
    post = res.posterior[G3].to_numpy()
    # MASS: predict(lda(g ~ x1 + x2 + x3))$posterior; Stata: predict, pr
    np.testing.assert_allclose(post, ref["lda_posterior"], atol=CLOSED)
    np.testing.assert_allclose(post, _stata_post(S, "lda", "pr", G3, 90), atol=CLOSED)
    assert res.predicted.tolist() == ref["lda_class"]
    assert res.predicted.tolist() == _vec(S, "discrim.lda.class", 90).tolist()
    # leave-one-out posteriors: MASS lda(CV = TRUE), Stata predict, loopr
    loo = res.loo()[G3].to_numpy()
    np.testing.assert_allclose(loo, ref["lda_cv_posterior"], atol=CLOSED)
    np.testing.assert_allclose(loo, _stata_post(S, "lda", "loopr", G3, 90), atol=CLOSED)
    # Stata: e(Ev) and estat loadings, unstandardized (with the constant)
    np.testing.assert_allclose(
        res.canonical["eigenvalue"], _mat(S, "discrim.lda.Ev", 1, 2)[0], rtol=CLOSED
    )
    np.testing.assert_allclose(
        res.loadings.to_numpy(), _mat(S, "discrim.lda.L_unstd", 4, 2), atol=CLOSED
    )
    # MASS reports singular values: svd^2 (g - 1) / (n - g) is the eigenvalue
    np.testing.assert_allclose(
        res.canonical["eigenvalue"],
        np.array(ref["lda_svd"]) ** 2 * (3 - 1) / (90 - 3),
        rtol=CLOSED,
    )


def test_lda_equal_priors_match_mass_and_stata(R, S):
    res = sp.discrim(_data("discrim"), "g", X3, priors="equal")
    post = res.posterior[G3].to_numpy()
    np.testing.assert_allclose(post, R["discrim"]["lda_equal_posterior"], atol=CLOSED)
    np.testing.assert_allclose(
        post, _stata_post(S, "lda_equal", "pr", G3, 90), atol=CLOSED
    )


def test_qda_matches_mass_and_stata(R, S):
    d = _data("discrim")
    ref = R["discrim"]
    res = sp.discrim(d, "g", X3, method="qda")
    post = res.posterior[G3].to_numpy()
    np.testing.assert_allclose(post, ref["qda_posterior"], atol=CLOSED)
    np.testing.assert_allclose(post, _stata_post(S, "qda", "pr", G3, 90), atol=CLOSED)
    loo = res.loo()[G3].to_numpy()
    np.testing.assert_allclose(loo, ref["qda_cv_posterior"], atol=CLOSED)
    np.testing.assert_allclose(loo, _stata_post(S, "qda", "loopr", G3, 90), atol=CLOSED)
    eq = sp.discrim(d, "g", X3, method="qda", priors="equal")
    np.testing.assert_allclose(
        eq.posterior[G3].to_numpy(), ref["qda_equal_posterior"], atol=CLOSED
    )


def test_naive_bayes_matches_e1071(R):
    # e1071::naiveBayes(g ~ x1 + x2 + x3): predict(type = "raw") and the
    # tables of group means and standard deviations
    ref = R["discrim"]
    res = sp.discrim(_data("discrim"), "g", X3, method="naive_bayes")
    np.testing.assert_allclose(
        res.posterior[G3].to_numpy(), ref["nb_posterior"], atol=CLOSED
    )
    np.testing.assert_allclose(res.means.to_numpy(), ref["nb_mean"], rtol=CLOSED)
    np.testing.assert_allclose(res.group_sd.to_numpy(), ref["nb_sd"], rtol=CLOSED)


@pytest.mark.parametrize(
    "key, kwargs, n_tied",
    [
        ("knn4_equal", dict(k=4, priors="equal"), 1),
        ("knn5", dict(k=5), 0),
    ],
)
def test_knn_matches_stata_discrim_knn(S, key, kwargs, n_tied):
    # discrim knn u v, group(g) k(.) priors(.): predict, pr and predict,
    # classification. The data are small integers, so distances tie; a row
    # whose two posteriors are equal is left unclassified (ties(missing),
    # Stata's default), which is the one missing value of the k(4) run.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # "1 rows are tied"
        res = sp.discrim(_data("knn"), "g", ["u", "v"], method="knn", **kwargs)
    np.testing.assert_allclose(
        res.posterior[[1, 2]].to_numpy(),
        _stata_post(S, key, "pr", [1, 2], 60),
        atol=CLOSED,
    )
    ref = _vec(S, f"discrim.{key}.class", 60)
    assert int(np.isnan(ref).sum()) == n_tied
    np.testing.assert_array_equal(res.predicted.to_numpy(dtype=float), ref)


def test_knn_ties_first_matches_stata(S):
    # discrim knn ..., ties(first): the tied row goes to the first group
    res = sp.discrim(
        _data("knn"), "g", ["u", "v"], method="knn", k=4, priors="equal", ties="first"
    )
    ref = _vec(S, "discrim.knn4_first.class", 60)
    assert not np.isnan(ref).any()
    np.testing.assert_array_equal(res.predicted.to_numpy(dtype=float), ref)


# --------------------------------------------------------------------- pca
@pytest.mark.parametrize("kind", ["correlation", "covariance"])
def test_pca_matches_stata_and_prcomp(R, S, kind):
    d = _data("factor")
    res = sp.pca(d, covariance=(kind == "covariance"))
    ev = res.eigenvalues["eigenvalue"].to_numpy()
    load = res.loadings.to_numpy()
    # Stata: pca a-f [, covariance] -> e(Ev), e(L); same sign rule as ours
    np.testing.assert_allclose(ev, _mat(S, f"pca.{kind}.Ev", 1, 6)[0], rtol=CLOSED)
    np.testing.assert_allclose(load, _mat(S, f"pca.{kind}.L", 6, 6), atol=CLOSED)
    # R: prcomp(d, scale. = ) -> sdev^2, rotation; R leaves the sign of a
    # column to LAPACK, so columns are compared up to sign
    ref = R["prcomp"][kind]
    np.testing.assert_allclose(ev, ref["eigenvalues"], rtol=CLOSED)
    rot = np.array(ref["rotation"])
    sign = np.sign((rot * load).sum(axis=0))
    np.testing.assert_allclose(load, rot * sign, atol=CLOSED)
    np.testing.assert_allclose(
        res.scores(d).to_numpy()[:5], np.array(ref["scores_head"]) * sign, atol=1e-11
    )


def test_pca_scores_and_unexplained_match_stata(S):
    d = _data("factor")
    scores = sp.pca(d).scores(d).to_numpy()
    # predict s1 s2, score
    np.testing.assert_allclose(
        scores[:, 0], _vec(S, "pca.correlation.s1", 300), atol=1e-11
    )
    np.testing.assert_allclose(
        scores[:, 1], _vec(S, "pca.correlation.s2", 300), atol=1e-11
    )
    # pca ..., components(2): e(Psi) (unexplained variances) and e(rho)
    two = sp.pca(d, n_components=2)
    np.testing.assert_allclose(
        two.unexplained.to_numpy(), _mat(S, "pca.k2.Psi", 1, 6)[0], atol=CLOSED
    )
    assert two.eigenvalues["cumulative"].iloc[1] == pytest.approx(
        S["pca.k2.rho"], rel=CLOSED
    )


# ------------------------------------------------------------------ factor
@pytest.mark.parametrize("method", ["pf", "pcf"])
def test_factor_closed_form_methods_match_stata(S, method):
    # factor a-f, pf|pcf factors(2): e(L), e(Psi), e(Ev), and the
    # independence test e(chi2_i)
    res = sp.factor(_data("factor"), method=method, n_factors=2)
    np.testing.assert_allclose(
        res.loadings.to_numpy(), _mat(S, f"factor.{method}.L", 6, 2), atol=CLOSED
    )
    np.testing.assert_allclose(
        res.uniqueness.to_numpy(), _mat(S, f"factor.{method}.Psi", 1, 6)[0], atol=CLOSED
    )
    np.testing.assert_allclose(
        res.eigenvalues["eigenvalue"].to_numpy(),
        _mat(S, f"factor.{method}.Ev", 1, 6)[0],
        atol=CLOSED,
    )
    assert res.lr_independence["chi2"] == pytest.approx(
        S[f"factor.{method}.chi2_i"], rel=CLOSED
    )
    assert res.lr_independence["df"] == S[f"factor.{method}.df_i"]


def test_factor_default_keeps_what_stata_keeps(S):
    # factor a-f (pf, mineigen(0)): e(f) retained factors
    assert sp.factor(_data("factor")).n_factors == int(S["factor.pf_default.f"])


def test_factor_ml_matches_stata_and_factanal(R, S):
    """Maximum likelihood, two factors.

    Both references were told to converge (Stata ``tolerance(1e-12)
    ltolerance(1e-14) nrtolerance(1e-12)``, R ``factr = 1``): at their
    defaults Stata's loadings are 2e-5 and R's uniquenesses 4e-6 from the
    maximum. Loadings and uniquenesses then agree to 1e-8 absolute (the
    discrepancy function is flat to second order there, so a difference of
    1e-16 in its value moves the argument by 1e-8); the statistic agrees to
    rounding.
    """
    d = _data("factor")
    n, p, k = 300, 6, 2
    # --- Stata's column order
    st = sp.factor(d, method="ml", n_factors=2, order="stata")
    np.testing.assert_allclose(
        st.loadings.to_numpy(), _mat(S, "factor.ml.L", 6, 2), atol=1e-7
    )
    np.testing.assert_allclose(
        st.uniqueness.to_numpy(), _mat(S, "factor.ml.Psi", 1, 6)[0], atol=1e-7
    )
    np.testing.assert_allclose(
        st.eigenvalues["eigenvalue"].to_numpy(),
        _mat(S, "factor.ml.Ev", 1, 2)[0],
        atol=1e-7,
    )
    assert st.lr_factors["chi2"] == pytest.approx(S["factor.ml.chi2_1"], rel=1e-9)
    assert st.lr_factors["df"] == S["factor.ml.df_1"]
    assert st.loglik == pytest.approx(S["factor.ml.ll"], rel=1e-9)
    assert st.lr_independence["chi2"] == pytest.approx(
        S["factor.ml.chi2_i"], rel=CLOSED
    )
    # --- R's column order (the default)
    ref = R["factanal"]
    r = sp.factor(d, method="ml", n_factors=2)
    np.testing.assert_allclose(r.loadings.to_numpy(), ref["loadings"], atol=1e-7)
    np.testing.assert_allclose(r.uniqueness.to_numpy(), ref["uniquenesses"], atol=1e-7)
    assert r.lr_factors["df"] == ref["dof"]
    # The statistic is a Bartlett multiple of the minimised discrepancy.
    # Stata and sp use n - (2p + 5)/6 - 2k/3, R uses n - 1 - (2p + 5)/6 -
    # 2k/3 (documented convention, see the Notes of sp.factor); the
    # discrepancy itself is the same number.
    ours = r.lr_factors["chi2"] / (n - (2 * p + 5) / 6 - 2 * k / 3)
    assert ours == pytest.approx(ref["objective"], rel=1e-9)
    assert ours == pytest.approx(
        ref["statistic"] / (n - 1 - (2 * p + 5) / 6 - 2 * k / 3), rel=1e-9
    )


def test_factor_ipf_is_the_fixed_point_stata_stops_short_of(S):
    """Iterated principal factors.

    Stata's ``factor, ipf`` has no tolerance option and stops here after
    25 passes, when the communalities still move by 6e-5 a pass;
    ``sp.factor`` iterates until they move by less than ``tol`` = 1e-8. The
    two therefore differ by 2e-4 in the uniquenesses, which is not parity.
    What is pinned: (1) Stata's numbers are exactly pass 25 of the same map
    started from the squared multiple correlations; (2) sp's answer is the
    fixed point of that map; (3) the gap between them is the size of
    Stata's remaining movement, not more.
    """
    d = _data("factor")
    psi_stata = _mat(S, "factor.ipf.Psi", 1, 6)[0]
    load_stata = _mat(S, "factor.ipf.L", 6, 2)

    corr = np.corrcoef(d.to_numpy(), rowvar=False)

    def one_pass(h):
        reduced = corr.copy()
        np.fill_diagonal(reduced, h)
        w, v = np.linalg.eigh(reduced)
        top = np.argsort(w)[::-1][:2]
        load = v[:, top] * np.sqrt(w[top])
        return load * np.sign(load.sum(axis=0)), (load**2).sum(axis=1)

    h = 1.0 - 1.0 / np.diag(np.linalg.inv(corr))
    for _ in range(25):
        load, h = one_pass(h)
    np.testing.assert_allclose(1.0 - h, psi_stata, atol=CLOSED)
    np.testing.assert_allclose(load, load_stata, atol=CLOSED)

    res = sp.factor(d, method="ipf", n_factors=2)
    h_sp = 1.0 - res.uniqueness.to_numpy()
    load_next, h_next = one_pass(h_sp)
    np.testing.assert_allclose(h_next, h_sp, atol=1e-7)  # tol = 1e-8 a pass
    np.testing.assert_allclose(load_next, res.loadings.to_numpy(), atol=1e-7)
    # geometric convergence at the rate Stata's last passes show (about
    # 0.78): the remaining distance is a small multiple of its last step
    assert np.abs(res.uniqueness.to_numpy() - psi_stata).max() < 5e-4
    assert np.abs(res.loadings.to_numpy() - load_stata).max() < 5e-4
