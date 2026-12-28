"""Options of the multivariate, copula and network functions, of ``fit_scm``
and of ``poststratify``.

R numbers: ``_fixtures/_generate_opt27_multi.R`` (igraph, sna, robustbase,
psych, copula, nnet). Stata numbers for the Stahel-Donoho estimator:
``_fixtures/_generate_opt27_sde_Stata.do`` (robmv).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.multivariate import robust_cov

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "opt27_multi_R.json").read_text(encoding="utf-8"))


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


# --------------------------------------------------------------- network
def test_label_propagation_has_the_distribution_of_igraph():
    """4,000 runs of igraph against 2,000 seeds here. The sweeps used to go on
    until no tied node moved, which merged communities: 2.36 on average
    against 2.55."""
    ref = REF["label_prop"]
    club = sp.karate_club()
    runs = [
        sp.community_detection(club, method="label_prop", seed=s) for s in range(2000)
    ]
    q = np.array([r.modularity for r in runs])
    se = np.sqrt(q.var() / len(q) + ref["q_sd"] ** 2 / 4000)
    assert abs(q.mean() - ref["q_mean"]) < 4 * se
    ours = np.bincount([r.n_communities for r in runs], minlength=7)[1:7]
    both = np.array([ours, ref["counts"]], float)
    both = np.column_stack([both[:, :4], both[:, 4:].sum(axis=1)])  # cells of 5+
    from scipy.stats import chi2_contingency

    assert chi2_contingency(both).pvalue > 1e-4


def test_label_propagation_ends_where_every_label_is_a_majority():
    club = sp.karate_club()
    A = club.adjacency_matrix
    A = np.asarray(A() if callable(A) else A, float)
    for seed in range(50):
        lab = sp.community_detection(club, method="label_prop", seed=seed).membership
        votes = A @ np.eye(lab.max() + 1)[lab.to_numpy()]
        assert (votes[np.arange(len(lab)), lab] == votes.max(axis=1)).all()


def _qap(name):
    return np.loadtxt(FIX / f"network_qap_{name}.csv", delimiter=",")


def test_netlm_permuting_the_outcome():
    """Coefficients as in sna; the p-values are two samples of permutations."""
    a, b = slice(0, 10), slice(10, 20)
    ref = REF["qapy"]
    fit = sp.netlm(
        _qap("Y")[a, a],
        [_qap("X1")[b, b], _qap("X2")[b, b]],
        directed=True,
        method="y",
        nperm=5000,
        seed=0,
    )
    close(fit.coefficients["coef"], ref["coef"], rtol=1e-10)
    col = next(c for c in fit.coefficients if c.startswith("p"))
    p, want = fit.coefficients[col].to_numpy()[1:], np.array(ref["two_sided"][1:])
    assert ((want > 0.05) & (want < 0.95)).all()
    se = np.sqrt(2 * want * (1 - want) / 5000)
    assert (np.abs(p - want) < 5 * se).all()


def test_direction_of_an_ergm():
    """``directed=`` on a matrix is the graph of that kind, whose estimates
    ``test_network_parity.py`` compares with R ergm."""
    A = np.loadtxt(FIX / "network_directed.csv", delimiter=",")
    ref = json.loads((FIX / "network_R.json").read_text(encoding="utf-8"))
    got = sp.ergm(A, terms=["edges", "mutual"], directed=True).coefficients
    close(got["estimate"], ref["ergm_directed"]["coef"], rtol=1e-12)
    close(got["se"], ref["ergm_directed"]["se"], rtol=1e-6)
    B = np.maximum(A, A.T)
    got = sp.ergm(B, terms=["edges", "triangles"], directed=False).coefficients
    graph = sp.network_graph(B, directed=False)
    want = sp.ergm(graph, terms=["edges", "triangles"]).coefficients
    close(got["estimate"], want["estimate"], rtol=1e-12)
    close(got["se"], want["se"], rtol=1e-12)


def test_iteration_limits_of_the_network_functions():
    g = sp.network_graph(
        np.loadtxt(FIX / "network_directed.csv", delimiter=","), directed=True
    )
    close(sp.pagerank(g, tol=1e-9), sp.pagerank(g, tol=1e-15, max_iter=5000), 1e-8)
    x = [_qap("X1"), _qap("X2")]
    kw = dict(directed=True, nperm=3, seed=0)
    a = sp.netlogit(_qap("Yb"), x, max_iter=25, **kw).coefficients["coef"]
    close(a, sp.netlogit(_qap("Yb"), x, max_iter=500, **kw).coefficients["coef"], 1e-10)


def test_scores_that_power_iteration_does_not_reach():
    """The surfer on a star alternates between centre and rim: after 1,000
    steps with ``alpha=0.999`` the scores were off by 29 percent, in silence.
    Two stars whose strengths differ by 0.12 percent do the same to HITS."""
    ref = REF["slow"]
    star = sp.network_graph(np.array(ref["star"], float), directed=False)
    for a, want in zip(ref["damping"], ref["pagerank"]):
        close(sp.pagerank(star, alpha=a), want, 1e-10)
        close(sp.pagerank(star, alpha=a, max_iter=2), want, 1e-10)
    close(sp.pagerank(star, max_iter=1), sp.pagerank(star), 1e-10)
    two = sp.network_graph(np.array(ref["two_stars"], float), directed=True)
    got = sp.hits(two)
    close(got["hub"], ref["hub"], atol=1e-10)
    close(got["authority"], ref["authority"], atol=1e-10)
    with pytest.warns(sp.ConvergenceWarning, match="alpha"):
        sp.pagerank(star, alpha=1.0)


# ---------------------------------------------------------- multivariate
@pytest.mark.parametrize("steps", [1, 3])
def test_ogk_steps(steps):
    x = json.loads((FIX / "robust_cov_parity.json").read_text(encoding="utf-8"))["x"]
    ref = REF["ogk"][f"k{steps}"]
    fit = robust_cov(x, "ogk", n_iter=steps)
    close(fit.center, ref["center"], 1e-10)
    close(np.ravel(fit["cov"]), ref["cov"], 1e-10)
    raw = robust_cov(x, "ogk", n_iter=steps, reweight=False)
    close(raw.center, ref["raw_center"], 1e-10)
    close(np.ravel(raw["cov"]), ref["raw_cov"], 1e-10)


@pytest.mark.parametrize("p", [1, 2])
def test_stahel_donoho_against_robmv(p):
    """The definition, and why Stata's ``robmv sd`` is not the same number.

    Both take the largest ``|z - med| / MAD`` over the normals of the
    hyperplanes through ``p`` rows. robmv uses the modified MAD, the mean of
    the order statistics ``ceil((n+p-1)/2)`` and ``floor((n+p-1)/2) + 1``,
    which is the MAD with one variable only, and it does not rescale the
    covariance to the normal distribution. The covariance here had the
    weights squared through 1.66.0.
    """
    x = json.loads((FIX / "robust_cov_parity.json").read_text(encoding="utf-8"))["x"]
    x = np.asarray(x, float)[:41, :p]
    n = len(x)
    stata = pd.read_csv(FIX / f"opt27_sde_Stata_{p}.csv")
    with np.errstate(all="ignore"):
        fit = robust_cov(x, "sde") if p > 1 else None

    def outlying(modified):
        o = np.zeros(n)
        for rows in itertools.combinations(range(n), p):
            if p == 1:
                z = x[:, 0]
            else:
                d = x[rows[0]] - x[rows[1]]
                z = x @ np.array([-d[1], d[0]])
            r = np.abs(z - np.median(z))
            s = np.sort(r)
            k = (n + p - 1) / 2
            mad = (s[int(np.ceil(k)) - 1] + s[int(np.floor(k))]) / 2
            mad = mad if modified else np.median(r)
            o = np.maximum(o, r / mad * 0.6744897501960817)
        return o

    theirs = outlying(True)
    close(theirs, stata["d"], 1e-12)
    from scipy.stats import chi2

    c = np.sqrt(chi2.ppf(0.5, p))
    w = (c / np.maximum(theirs, c)) ** 2
    close(w, stata["w"], 1e-12)
    m = w @ x / w.sum()
    close(m, stata[[f"m{j + 1}" for j in range(p)]].iloc[0], 1e-12)
    D = x - m
    close(
        np.diag((D.T * w) @ D / w.sum()) * n / (n - 1),
        stata[[f"v{j + 1}" for j in range(p)]].iloc[0],
        1e-10,
    )
    if fit is None:
        close(outlying(False), theirs, 1e-12)
        return
    close(fit.outlyingness, outlying(False), 1e-10)
    w = (c / np.maximum(outlying(False), c)) ** 2
    m = w @ x / w.sum()
    close(fit.center, m, 1e-10)
    D = x - m
    V = (D.T * w) @ D / w.sum()
    d2 = np.einsum("ij,ij->i", D @ np.linalg.inv(V), D)
    close(fit["cov"], V * np.median(d2) / chi2.ppf(0.5, p), 1e-10)


@pytest.mark.parametrize("p", [2, 3])
def test_stahel_donoho_equals_robmv_with_repeated_rows(p):
    """Every row occurs two or four times, which makes the modified MAD of
    robmv the plain one. Outlyingness, weights and centre are then equal, and
    the covariance is robmv's times one factor, the consistency factor."""
    from scipy.stats import chi2

    fit = robust_cov(pd.read_csv(FIX / f"opt27_sde_ties_{p}.csv"), "sde")
    stata = pd.read_csv(FIX / f"opt27_sde_ties_Stata_{p}.csv")
    close(fit.outlyingness, stata["d"], 1e-10)  # 1e-12 observed
    close(fit.weights, stata["w"], 1e-10)
    axes = range(1, p + 1)
    m = stata[[f"m{j}" for j in axes]].iloc[0].to_numpy()
    V = stata[[f"v{j}{k}" for j in axes for k in axes]].iloc[0].to_numpy()
    close(fit.center, m, 1e-10)
    ours, V = np.asarray(fit["cov"], float), V.reshape(p, p)
    D = pd.read_csv(FIX / f"opt27_sde_ties_{p}.csv").to_numpy() - m
    d2 = np.einsum("ij,ij->i", D @ np.linalg.inv(V), D)
    close(ours, V * np.median(d2) / chi2.ppf(0.5, p), 1e-10)
    s = np.sqrt(np.diag(V))
    close(fit["cor"], V / np.outer(s, s), 1e-10)
    # copies that differ by rounding used to add a direction of pure noise
    x = pd.read_csv(FIX / f"opt27_sde_ties_{p}.csv").to_numpy()
    x = x * (1 + np.random.default_rng(p).integers(-2, 3, x.shape) * 1.1e-16)
    close(robust_cov(x, "sde").outlyingness, stata["d"], 1e-10)


def test_random_starts_of_the_robust_covariance():
    """With at most 20,000 subsets all of them are used, whatever the number
    asked for; beyond that more starts find an ellipsoid at least as small."""
    x = json.loads((FIX / "robust_cov_parity.json").read_text(encoding="utf-8"))["x"]
    for method in ("mcd", "mve", "sde"):
        a, b = (robust_cov(x, method, n_resample=k, seed=k) for k in (3, 700))
        close(a.center, b.center, 1e-13)
        close(np.ravel(a["cov"]), np.ravel(b["cov"]), 1e-12)
    x = np.random.default_rng(0).normal(size=(150, 4))
    x[:30] += 6
    few, many = (
        np.linalg.det(robust_cov(x, "mcd", n_resample=k, reweight=False)["cov"])
        for k in (5, 3000)
    )
    assert many <= few * (1 + 1e-12)


@pytest.mark.parametrize("ref", REF["recenter"], ids=lambda r: f"rank{r['rank']}")
def test_means_estimated_with_the_components(ref):
    data = pd.read_csv(FIX / "pca_impute_R_data.csv")
    fit = sp.pca_impute(
        data,
        n_components=ref["rank"],
        penalty=ref["penalty"],
        scale=ref["scale"],
        recenter=True,
        tol=1e-13,
        max_iter=100_000,
    )
    hole = data.isna().to_numpy()
    got = fit.completed.to_numpy().T[hole.T]
    close(got, ref["filled"], 1e-7)


def test_held_out_error_of_pca_impute():
    """``cv_error`` recomputed: each part of the observed cells is left out
    and predicted, in standard deviations of the column."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 2)) @ rng.normal(size=(2, 6))
    X += rng.normal(scale=0.3, size=X.shape)
    X[rng.random(X.shape) < 0.05] = np.nan
    data = pd.DataFrame(X, columns=list("abcdef"))
    kw = dict(tol=1e-5, max_iter=2000)
    fit = sp.pca_impute(data, n_components=[1, 2], n_folds=3, seed=4, **kw)
    seen = ~np.isnan(X)
    cells = np.flatnonzero(seen.ravel())
    fold = np.full(X.size, -1)
    fold[np.random.default_rng(4).permutation(cells)] = np.arange(len(cells)) % 3
    fold = fold.reshape(X.shape)
    sd = np.nanstd(X, axis=0, ddof=1)
    for rank, error in zip((1, 2), fit.cv["cv_error"]):
        total = 0.0
        for f in range(3):
            part = data.mask(fold == f)
            full = sp.pca_impute(part, n_components=rank, **kw).completed
            total += np.sum(((X - full.to_numpy()) / sd)[fold == f] ** 2)
        close(error, total / len(cells), 1e-10)


def test_components_and_factors_kept_by_eigenvalue():
    d = pd.read_csv(FIX / "pca_impute_R_data.csv").dropna()
    ref = REF["eigen"]
    fit = sp.pca(d, min_eigenvalue=0.5)
    assert fit.loadings.shape[1] == ref["k_pca"] == 2
    close(fit.eigenvalues.iloc[:, 0], ref["values"], 1e-10)
    pcf = sp.factor(d, method="pcf", min_eigenvalue=0.5)
    close(np.abs(pcf.loadings), ref["pcf"], 1e-9)
    pf = sp.factor(d, method="pf", min_eigenvalue=0.2)
    close(np.abs(pf.loadings), ref["pf"], 1e-9)
    assert sp.factor(d, method="pf").loadings.shape[1] == ref["k_pf"]
    assert sp.factor(d, method="pf", min_eigenvalue=1).loadings.shape[1] == 1


def test_stopping_rules_of_the_multivariate_functions():
    d = pd.read_csv(FIX / "pca_impute_R_data.csv").dropna()
    a = sp.factor(d, method="ipf", n_factors=1, tol=1e-8, maxiter=5000)
    b = sp.factor(d, method="ipf", n_factors=1, tol=1e-13, maxiter=50_000)
    close(a.loadings, b.loadings, 1e-6)
    a = sp.kmeans(d, 3, start="firstk", max_iter=100)
    b = sp.kmeans(d, 3, start="firstk")
    assert a.labels.tolist() == b.labels.tolist()


def test_variables_name_the_columns():
    d = pd.read_csv(FIX / "pca_impute_R_data.csv")
    names = list(d.columns[:3])
    a = sp.pca_impute(d, names, n_components=1).completed
    close(a[names], sp.pca_impute(d[names], n_components=1).completed, 1e-12)
    d = d.dropna()
    a, b = (sp.kmeans(d, 2, names, start="firstk"), sp.kmeans(d[names], 2, start="firstk"))  # fmt: skip
    assert a.labels.tolist() == b.labels.tolist()
    a, b = sp.hclust(d, names).cut(3), sp.hclust(d[names]).cut(3)
    assert np.array_equal(np.asarray(a), np.asarray(b))


# --------------------------------------------------------------- copulas
@pytest.mark.parametrize("ref", REF["mix"], ids=["shares", "rescaled"])
def test_mixture_weights(ref):
    mix = sp.copula(["clayton", "gumbel"], [2.0, 1.8], weights=ref["w"])
    u = np.array(ref["u"])
    close(mix.pdf(u), ref["pdf"], 1e-10)
    close(mix.cdf(u), ref["cdf"], 1e-10)


# --------------------------------------------------------------- fit_scm
def _ab():
    return pd.read_csv(FIX / "opt27_design_ab.csv").dropna()


def test_logit_mechanisms():
    d = _ab()
    ref = REF["logit"]
    scm = sp.fit_scm(d, "x1 -> d; x2 -> d")
    close(scm.mechanisms["d"].probabilities(d[["x1", "x2"]])[:, 1], ref["p"], 1e-7)
    d["cls"] = ref["cls"]
    scm = sp.fit_scm(d, "x1 -> cls; x2 -> cls", mechanisms={"cls": "logit"})
    # nnet's optimiser leaves about 3e-7 of a probability
    close(scm.mechanisms["cls"].probabilities(d[["x1", "x2"]]), ref["multi"], 1e-6)


@pytest.mark.parametrize("kind", ["spline", "boosting"])
def test_flexible_mechanisms_are_the_scikit_learn_models(kind):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    d = _ab()
    model = (
        HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=8, random_state=0
        )
        if kind == "boosting"
        else make_pipeline(
            SplineTransformer(n_knots=7, degree=3, extrapolation="linear"),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 3, 13)),
        )
    )
    graph = "x1 -> d; x1 -> y; x2 -> y; d -> y"
    named = sp.fit_scm(d, graph, regressor=kind)
    by_node = sp.fit_scm(d, graph, mechanisms={"y": kind})
    given = sp.fit_scm(d, graph, regressor=model)
    X = d[named.mechanisms["y"].parents]
    want = model.fit(X.to_numpy(float), d["y"]).predict(X.to_numpy(float))
    for scm in (named, by_node, given):
        close(scm.mechanisms["y"].mean(X), want, 1e-10)
    one = X.assign(d=1.0).to_numpy(float), X.assign(d=0.0).to_numpy(float)
    effect = np.mean(model.predict(one[0]) - model.predict(one[1]))
    close(named.average_effect("y", "d", n_boot=0).estimate, effect, 1e-9)


def test_gaussian_root_and_refused_mechanisms():
    d = _ab()
    scm = sp.fit_scm(d, "x1 -> y", mechanisms={"x1": "gaussian"})
    root = scm.mechanisms["x1"]
    close([root.mean, root.sd], [d["x1"].mean(), d["x1"].std(ddof=0)], 1e-12)
    # one class per distinct number of a continuous y
    for kind in ("logit", "boosting-classifier", "spliny"):
        with pytest.raises(MethodIncompatibility, match="regressor"):
            sp.fit_scm(d, "x1 -> y", regressor=kind)


# ----------------------------------------------------------- poststratify
@pytest.mark.parametrize("rule", ["zero", "sample"])
def test_poststratify_cells_of_an_unsampled_group(rule):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"g": np.repeat(np.arange(8), 12), "x": rng.normal(size=96)})
    d["y"] = d["x"] + rng.normal(size=8)[d["g"]] + rng.normal(size=96)
    fit = sp.bayes_mixed("y ~ x", d, group="g", draws=300, burnin=200, seed=1)
    cells = pd.DataFrame({"g": [0, 1, 50, 50], "x": [0.1, 0, 1, -1], "N": [5, 9, 7, 2]})
    with pytest.raises(MethodIncompatibility, match="not in the estimation"):
        sp.poststratify(fit, cells)
    got = sp.poststratify(fit, cells, new_groups=rule).table.loc["overall"]
    draws = fit.posterior_epred(cells, new_groups=rule)
    share = draws @ (cells["N"].to_numpy() / 23)
    close(got["estimate"], share.mean(), 1e-12)
    if rule == "zero":  # the group effect at its mean
        flat = fit.posterior_epred(cells, include_random=False)
        close(draws[:, 2:], flat[:, 2:], 1e-12)
