"""sp.gamma_lasso, sp.dmr and the new options of sp.glmnet / sp.lasso_select."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility
from statspai.selection._multinomial_cd import centre_rows

X = [f"x{j}" for j in range(8)]


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(4)
    M = rng.normal(size=(150, 8)) @ np.diag(np.linspace(0.5, 3, 8))
    M[:, 5] = rng.binomial(1, 0.1, 150)  # mostly zeros
    d = pd.DataFrame(M, columns=X)
    index = M[:, 0] - 0.4 * M[:, 2]
    d["y"] = index + rng.normal(size=150)
    d["b"] = (index + rng.logistic(size=150) > 0).astype(int)
    d["n"] = rng.poisson(np.exp(0.5 * index))
    d["m"] = np.array(["a", "b", "c"])[
        np.argmax(np.c_[index, -index, 0 * index] + rng.gumbel(size=(150, 3)), axis=1)
    ]
    return d


def _kkt(fit, d, y, family, gamma_weights=None):
    """Largest violation of the optimality conditions at the selected fit."""
    M = d[X].to_numpy()
    eta = fit.intercept + M @ fit.params.to_numpy()
    mean = {"gaussian": eta, "binomial": 1 / (1 + np.exp(-eta)), "poisson": np.exp(eta)}
    score = M.T @ (d[y].to_numpy() - mean[family]) / len(d)
    cost = fit.penalty * M.std(axis=0)
    b = fit.params.to_numpy()
    on = b != 0
    return max(
        np.abs(score[on] - cost[on] * np.sign(b[on])).max(initial=0.0),
        (np.abs(score[~on]) - cost[~on]).max(initial=0.0),
    )


@pytest.mark.parametrize(
    "family,y", [("gaussian", "y"), ("binomial", "b"), ("poisson", "n")]
)
def test_lasso_solution_meets_the_optimality_conditions(frame, family, y):
    fit = sp.gamma_lasso(frame, y, X, family=family)
    assert 0 < fit.n_nonzero < 8
    assert _kkt(fit, frame, y, family) < 1e-8


def test_gamma_lasso_without_penalty_is_the_glm(frame):
    fit = sp.gamma_lasso(
        frame, "n", X, family="poisson", gamma=3, lambda_=[0.5, 0.0], select="aic"
    )
    last = fit.coef(2)
    ml = sp.poisson(data=frame, y="n", x=X)
    np.testing.assert_allclose(last[X], ml.params[X], atol=1e-7)
    assert fit.path["df"].iloc[-1] == pytest.approx(9.0)


def test_concave_penalty_removes_the_shrinkage_of_a_strong_signal():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(400, 40))
    d = pd.DataFrame(M, columns=[f"v{j}" for j in range(40)])
    d["y"] = 2 * d.v0 + rng.normal(size=400)
    names = list(d.columns[:-1])
    ols = np.polyfit(d.v0, d.y, 1)[0]
    lasso = sp.gamma_lasso(d, "y", names, select="bic")
    concave = sp.gamma_lasso(d, "y", names, gamma=10, select="bic")
    assert ols - lasso.params["v0"] > 0.05  # the lasso shrinks it
    assert abs(concave.params["v0"] - ols) < 0.02
    assert (concave.params.drop("v0") == 0).all()


def test_free_predictor_is_never_dropped(frame):
    fit = sp.gamma_lasso(frame, "y", X, free=["x7"])
    first = fit.coef(1)
    slope = np.polyfit(frame["x7"], frame["y"], 1)[0]
    assert first["x7"] == pytest.approx(slope, rel=1e-8)
    assert (first[X[:-1]] == 0).all()


@pytest.mark.parametrize("family,y", [("gaussian", "y"), ("binomial", "b")])
def test_sparse_input_gives_the_dense_fit(frame, family, y):
    S = sparse.csc_matrix(frame[X])
    a = sp.gamma_lasso(S, frame[y].to_numpy(), family=family, gamma=1)
    b = sp.gamma_lasso(frame, y, X, family=family, gamma=1)
    np.testing.assert_allclose(a.params, b.params, atol=1e-12)
    for alpha in (0.0, 0.7):
        a = sp.glmnet(S, frame[y].to_numpy(), family=family, alpha=alpha, cv=False)
        b = sp.glmnet(frame, y, X, family=family, alpha=alpha, cv=False)
        np.testing.assert_allclose(a.coefficients, b.coefficients, atol=1e-7)
        np.testing.assert_allclose(a.predict(S), b.predict(frame), atol=1e-7)


def test_glmnet_information_criteria_on_the_lasso_path(frame):
    fit = sp.glmnet(frame, "y", X, rule="aicc")
    table = fit.coefficients[X].to_numpy()
    n, d = len(frame), (table != 0).sum(axis=1) + 1.0
    resid = frame["y"].to_numpy()[:, None] - (
        fit.coefficients["intercept"].to_numpy() + frame[X].to_numpy() @ table.T
    )
    m2 = n * np.log((resid**2).mean(axis=0))
    np.testing.assert_allclose(fit.path["aicc"], m2 + 2 * d * n / (n - d - 1))
    np.testing.assert_allclose(fit.path["bic"], m2 + np.log(n) * d)
    assert fit.penalty == fit.path["lambda"][fit.path["aicc"].idxmin()]
    assert fit.cv is None


def test_glmnet_in_the_scaling_of_scikit_learn(frame):
    ElasticNet = pytest.importorskip("sklearn.linear_model").ElasticNet
    for alpha, lam in [(0.2, 0.3), (0.5, 0.05), (0.9, 0.1)]:
        want = ElasticNet(alpha=lam, l1_ratio=alpha, tol=1e-13, max_iter=10**6)
        want.fit(frame[X], frame["y"])
        kwargs = dict(alpha=alpha, lambda_=lam, cv=False, standardize=False)
        fit = sp.glmnet(frame, "y", X, standardize_response=False, **kwargs)
        np.testing.assert_allclose(fit.params, want.coef_, atol=2e-9)
        assert fit.intercept == pytest.approx(want.intercept_, abs=2e-9)
        # glmnet's own scaling: the ridge part divided by sd(y)
        sd = frame["y"].std(ddof=0)
        c = alpha + (1 - alpha) / sd
        other = ElasticNet(alpha=lam * c, l1_ratio=alpha / c, tol=1e-13)
        other.set_params(max_iter=10**6).fit(frame[X], frame["y"])
        fit = sp.glmnet(frame, "y", X, **kwargs)
        np.testing.assert_allclose(fit.params, other.coef_, atol=2e-9)


@pytest.mark.parametrize("kind", ["ungrouped", "grouped"])
def test_multinomial_optimality_and_unpenalised_limit(frame, kind):
    lam = 0.05
    fit = sp.glmnet(
        frame,
        "m",
        X,
        family="multinomial",
        type_multinomial=kind,
        lambda_=lam,
        cv=False,
    )
    M = frame[X].to_numpy()
    Y = np.array([frame["m"] == c for c in fit.classes], dtype=float).T
    G = (Y - fit.predict(frame).to_numpy()).T @ (M / M.std(axis=0)) / len(M)
    B = fit.params.to_numpy()
    if kind == "ungrouped":
        on = B != 0
        np.testing.assert_allclose(G[on], lam * np.sign(B[on]), atol=1e-9)
        assert (np.abs(G[~on]) <= lam + 1e-9).all()
    else:
        size = np.sqrt((G**2).sum(axis=0))
        on = (B != 0).any(axis=0)
        np.testing.assert_allclose(size[on], lam, rtol=1e-8)
        assert (size[~on] <= lam + 1e-9).all()
        np.testing.assert_allclose(B.sum(axis=0), 0, atol=1e-12)
    ml = sp.mlogit(data=frame, y="m", x=X[:2])
    free = sp.glmnet(
        frame,
        "m",
        X[:2],
        family="multinomial",
        type_multinomial=kind,
        lambda_=[0.1, 0.0],
        cv=False,
    )
    np.testing.assert_allclose(
        free.predict(frame), np.asarray(ml.predict(data=frame)), atol=1e-7
    )


def test_centring_minimises_the_elastic_net_penalty():
    rng = np.random.default_rng(1)
    B = rng.normal(size=(5, 4))
    for alpha in (0.0, 0.3, 0.8, 1.0):

        def size(C):
            return (alpha * np.abs(C) + (1 - alpha) / 2 * C**2).sum(axis=1)

        best = size(centre_rows(B, alpha, False))
        shifts = np.linspace(-3, 3, 2001)
        grid = np.min([size(B - t) for t in shifts], axis=0)
        assert (best <= grid + 1e-12).all()


def test_dmr_is_one_poisson_gamma_lasso_per_category(frame):
    rng = np.random.default_rng(2)
    P = np.exp(np.outer(frame["x0"], [0, 0.5, -0.5]))
    C = np.array([rng.multinomial(12, p / p.sum()) for p in P])
    d = frame.assign(u=C[:, 0], v=C[:, 1], w=C[:, 2])
    fit = sp.dmr(d, ["u", "v", "w"], X, gamma=1)
    one = sp.gamma_lasso(
        d, "v", X, family="poisson", gamma=1, offset=np.full(len(d), np.log(12.0))
    )
    np.testing.assert_allclose(fit.params.loc["v"], one.params, atol=1e-7)
    assert fit.penalty["v"] == pytest.approx(one.penalty)
    np.testing.assert_allclose(fit.predict(d).sum(axis=1), 1.0)
    # the same numbers from sparse matrices
    other = sp.dmr(sparse.csr_matrix(d[X]), sparse.csr_matrix(C), gamma=1)
    np.testing.assert_allclose(other.params, fit.params, atol=1e-9)


def test_mnir_projection_recovers_the_covariate():
    # x ~ multinomial(m, exp(a + v phi)): z = x'phi / m is sufficient for v
    rng = np.random.default_rng(3)
    v = rng.normal(size=300)
    phi = np.linspace(-1, 1, 12)
    P = np.exp(np.outer(v, phi))
    C = np.array([rng.multinomial(200, p / p.sum()) for p in P])
    fit = sp.dmr(pd.DataFrame({"v": v}), pd.DataFrame(C), ["v"])
    z = fit.project(C)
    assert np.corrcoef(z["v"], v)[0, 1] > 0.97
    assert (z["m"] == 200).all()
    np.testing.assert_allclose(z["v"], C @ fit.params["v"].to_numpy() / 200)


def test_lasso_select_aicc(frame):
    fit = sp.lasso_select(frame, "y", X, method="aicc", verbose=False)
    hist = pd.DataFrame(fit.history)
    n, d = len(frame), hist["n_selected"] + 1.0
    aicc = n * np.log(hist["rss"] / n) + 2 * d * n / (n - d - 1)
    best = hist["lambda"][aicc.idxmin()]
    assert fit.lasso_path["lambda_best"] == pytest.approx(best)
    # more candidates than rows: no criterion where no degree of freedom is left
    rng = np.random.default_rng(0)
    wide = pd.DataFrame(rng.normal(size=(20, 40))).add_prefix("z")
    wide["y"] = 3 * wide["z0"] + rng.normal(size=20)
    names = list(wide.columns[:-1])
    small = sp.lasso_select(wide, "y", names, method="aicc", verbose=False)
    greedy = sp.lasso_select(wide, "y", names, method="aic", verbose=False)
    assert "z0" in small.selected
    assert len(small.selected) < len(greedy.selected)


def test_errors_say_what_to_do(frame):
    with pytest.raises(MethodIncompatibility, match="family"):
        sp.gamma_lasso(frame, "y", X, family="multinomial")
    with pytest.raises(MethodIncompatibility, match="select"):
        sp.gamma_lasso(frame, "y", X, select="cp")
    with pytest.raises(ColumnNotFound):
        sp.gamma_lasso(frame, "y", X, free=["nope"])
    with pytest.raises(MethodIncompatibility, match="type_multinomial"):
        sp.glmnet(frame, "m", X, family="multinomial", type_multinomial="x")
    with pytest.raises(MethodIncompatibility, match="both"):
        sp.dmr(frame.assign(u=1, v=2), ["u", "v"], ["u", "x0"])
    with pytest.raises(MethodIncompatibility, match="bins"):
        sp.dmr(frame.assign(u=1, v=2), ["u", "v"], X, bins=1)


def test_dmr_refuses_text_counts():
    d = pd.DataFrame({"v": [0.0, 1.0, 2.0], "w": ["a", "b", "a"], "n": [1, 2, 3]})
    with pytest.raises(MethodIncompatibility, match="do not hold numbers"):
        sp.dmr(d, ["w", "n"], ["v"])
