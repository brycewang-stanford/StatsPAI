"""Book problem reports of December 2026: selection, multivariate, nls,
spec_curve and the specification-search warning.

Reference numbers come from Stata 18 or R; the command that produced each
is in the comment next to it. The data are simulated with fixed seeds and
rounded to three decimals, which is also what the reference software read.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def _stepwise_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 60
    X = rng.normal(size=(n, 6))
    X[:, 3] += 0.6 * X[:, 0]
    y = 1 + 0.8 * X[:, 0] - 0.5 * X[:, 2] + 0.3 * X[:, 4] + rng.normal(size=n)
    d = pd.DataFrame(np.round(X, 3), columns=[f"x{j}" for j in range(1, 7)])
    d["y"] = np.round(y, 3)
    return d


X6 = [f"x{j}" for j in range(1, 7)]


# ---------------------------------------------------------------------------
# timeseries:brooks:2 -- forward selection by p-value with pe > pr
# ---------------------------------------------------------------------------


def test_stepwise_forward_pvalue_entry_above_removal_threshold():
    d = _stepwise_data()
    # Stata 18: stepwise, pe(.2): regress y x1 x2 x3 x4 x5 x6
    #   adds x1 (p 0.0000), x3 (0.0064), x5 (0.1157)
    res = sp.stepwise(
        d, "y", X6, method="forward", criterion="pvalue", alpha_in=0.2, verbose=False
    )
    assert res.selected == ["x1", "x3", "x5"]
    # Stata 18: stepwise, pe(.05): ... adds x1, x3
    res = sp.stepwise(
        d, "y", X6, method="forward", criterion="pvalue", alpha_in=0.05, verbose=False
    )
    assert res.selected == ["x1", "x3"]


def test_stepwise_both_still_refuses_entry_above_removal():
    d = _stepwise_data()
    with pytest.raises(MethodIncompatibility, match="alpha_in"):
        sp.stepwise(
            d, "y", X6, method="both", criterion="pvalue", alpha_in=0.2, verbose=False
        )


# ---------------------------------------------------------------------------
# categorical:islp:2 -- Mallows' Cp and the forward path
# ---------------------------------------------------------------------------

# R 4.x, leaps: s <- summary(regsubsets(y ~ ., data = d, method = "forward",
#   nvmax = 6)); s$cp and s$which
LEAPS_CP = [
    8.17454360190,
    2.26327421118,
    1.80986249756,
    3.19113091466,
    5.00000501063,
    7.00000000000,
]
LEAPS_RSS = [
    76.1241371142,
    66.7397531818,
    63.8295049867,
    63.0955627534,
    62.8688483320,
    62.8688423883,
]
LEAPS_WHICH = [
    ["x1"],
    ["x1", "x3"],
    ["x1", "x3", "x5"],
    ["x1", "x3", "x5", "x6"],
    ["x1", "x3", "x4", "x5", "x6"],
    X6,
]


def test_stepwise_forward_path_matches_leaps():
    res = sp.stepwise(
        _stepwise_data(),
        "y",
        X6,
        method="forward",
        criterion="cp",
        path=True,
        verbose=False,
    )
    path = res.path.set_index("size")
    # leaps prints 12 significant digits
    np.testing.assert_allclose(path.loc[1:, "cp"], LEAPS_CP, rtol=1e-10)
    np.testing.assert_allclose(path.loc[1:, "rss"], LEAPS_RSS, rtol=1e-10)
    for size, which in enumerate(LEAPS_WHICH, start=1):
        assert sorted(path.loc[size, "variables"]) == which
    # Cp is smallest at three regressors and rises after: the forward search
    # stops there
    assert sorted(res.selected) == ["x1", "x3", "x5"]
    assert res.final_model["cp"] == pytest.approx(LEAPS_CP[2], rel=1e-10)
    # the history records the model after every move
    assert res.history["variables"].iloc[-1] == res.selected


def test_stepwise_cp_agrees_with_best_subset_definition():
    d = _stepwise_data()
    sw = sp.stepwise(
        d, "y", X6, method="backward", criterion="cp", path=True, verbose=False
    )
    bs = sp.best_subset(d, "y", X6, criterion="cp")
    # the full model: Cp = k (= 7 with the intercept) by construction
    full = sw.path.set_index("size").loc[6]
    assert full["cp"] == pytest.approx(7.0, rel=1e-12)
    row = bs.history.set_index("size").loc[6]
    assert row["cp"] == pytest.approx(full["cp"], rel=1e-12)


def test_stepwise_path_refuses_both():
    with pytest.raises(MethodIncompatibility, match="path"):
        sp.stepwise(_stepwise_data(), "y", X6, method="both", path=True, verbose=False)


def test_stepwise_cp_needs_residual_df():
    d = _stepwise_data().head(6)
    with pytest.raises(MethodIncompatibility, match="cp"):
        sp.stepwise(d, "y", X6, method="forward", criterion="cp", verbose=False)


# ---------------------------------------------------------------------------
# causal:clarke:A5 -- the lasso path solves the problem it states
# ---------------------------------------------------------------------------


def _old_lasso_path(X, y, lambdas, max_iter=1000, tol=1e-6):
    """Plain coordinate descent, as lasso_select ran it until December 2026."""
    n, p = X.shape
    out = np.zeros((len(lambdas), p))
    beta = np.zeros(p)
    norms = (X**2).sum(axis=0)
    for i, lam in enumerate(lambdas):
        for _ in range(max_iter):
            old = beta.copy()
            for j in range(p):
                z = X[:, j] @ (y - X @ beta + X[:, j] * beta[j]) / n
                d = norms[j] / n
                beta[j] = np.sign(z) * max(abs(z) - lam, 0.0) / d
            if np.max(np.abs(beta - old)) < tol:
                break
        out[i] = beta
    return out


@pytest.mark.parametrize("shape", [(150, 12), (25, 40)])
def test_lasso_select_path_is_the_solution(shape):
    from statspai.selection.stepwise import _lambda_grid, _lasso_path

    rng = np.random.default_rng(5)
    n, p = shape
    X = rng.normal(size=(n, p))
    X[:, 1] += 0.8 * X[:, 0]
    X = (X - X.mean(0)) / X.std(0)
    y = X[:, 0] - 0.5 * X[:, 2] + rng.normal(size=n)
    y = y - y.mean()
    lams = _lambda_grid(X, y, 15)
    new = _lasso_path(X, y, lams)
    # coordinate descent run to rounding finds the same coefficients
    old = _old_lasso_path(X, y, lams, max_iter=100_000, tol=1e-13)
    np.testing.assert_allclose(new, old, atol=1e-9)
    # and the lasso's optimality conditions hold at every penalty
    for lam, b in zip(lams, new):
        g = X.T @ (y - X @ b) / n
        on = b != 0
        assert np.all(np.abs(g[~on]) <= lam * (1 + 1e-9))
        np.testing.assert_allclose(g[on], lam * np.sign(b[on]), atol=1e-12)


def test_lasso_select_does_not_depend_on_the_units_of_y():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(80, 20))
    y = X[:, 0] - X[:, 1] + rng.normal(size=80)
    x = [f"v{j}" for j in range(20)]
    fits = []
    for unit in (1.0, 1e-6, 1e6):
        d = pd.DataFrame(X, columns=x).assign(y=unit * y)
        fits.append(sp.lasso_select(d, "y", x, method="bic", verbose=False))
    for unit, fit in zip((1e-6, 1e6), fits[1:]):
        assert fit.selected == fits[0].selected
        assert fit.lasso_path["lambda_best"] == pytest.approx(
            unit * fits[0].lasso_path["lambda_best"], rel=1e-9
        )


def test_lasso_select_says_when_the_descent_is_cut_short():
    # a repeated column has no unique coefficients to solve for, so the
    # result rests on the descent and its stopping rule
    rng = np.random.default_rng(8)
    X = rng.normal(size=(60, 4))
    X = np.column_stack([X, X[:, 0]])
    d = pd.DataFrame(X, columns=list("abcde")).assign(y=X[:, 0] + rng.normal(size=60))
    with pytest.warns(ConvergenceWarning, match="max_iter"):
        sp.lasso_select(
            d, "y", list("abcde"), method="bic", verbose=False, max_iter=1, tol=1e-14
        )


def test_lasso_select_cv_many_controls_finishes():
    rng = np.random.default_rng(1)
    n, p = 400, 120
    X = rng.normal(size=(n, p))
    df = pd.DataFrame(X, columns=[f"v{j}" for j in range(p)])
    df["y"] = 2 * X[:, 0] - X[:, 1] + rng.normal(size=n)
    res = sp.lasso_select(df, "y", list(df.columns[:-1]), method="cv", verbose=False)
    assert {"v0", "v1"} <= set(res.selected)


# ---------------------------------------------------------------------------
# other:gaillac B2 / turrell B8 -- shrinkage intercept on the original scale
# ---------------------------------------------------------------------------


def _shrink_data() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 80
    X = rng.normal(size=(n, 5)) * [1, 2, 3, 0.5, 4] + [1, -2, 0, 5, 3]
    y = 1 + X @ [0.5, 0, -0.3, 1, 0.2] + rng.normal(size=n)
    d = pd.DataFrame(X, columns=list("abcde"))
    d["y"] = y
    d["fold"] = np.arange(n) % 4
    return d


@pytest.mark.parametrize("standardize", [False, True])
def test_shrinkage_original_scale_matches_sklearn_ridge(standardize):
    from sklearn.linear_model import Ridge

    d = _shrink_data()
    cols = list("abcde")
    fit = sp.shrinkage(
        d, "y", cols, method="ridge", penalty=3.0, n_folds=None, standardize=standardize
    )
    Xs = d[cols]
    if standardize:
        Xs = (Xs - Xs.mean()) / Xs.std(ddof=1)
    ref = Ridge(alpha=3.0).fit(Xs, d["y"])
    scale = d[cols].std(ddof=1).to_numpy() if standardize else np.ones(5)
    # closed form (both solve the same normal equations)
    np.testing.assert_allclose(fit.params_original, ref.coef_ / scale, rtol=1e-10)
    if not standardize:
        assert fit.intercept_original == pytest.approx(ref.intercept_, rel=1e-10)
    # the centred-predictor intercept is the mean of y
    assert fit.intercept == pytest.approx(d["y"].mean(), rel=1e-12)
    # identity: the two parameterisations predict the same
    np.testing.assert_allclose(
        fit.predict(d),
        fit.intercept_original + d[cols].to_numpy() @ fit.params_original,
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# categorical:dogan:13 / 1 -- foldid= and the CV tolerance
# ---------------------------------------------------------------------------


def test_shrinkage_foldid_equals_hand_rolled_cv():
    from sklearn.linear_model import Lasso

    d = _shrink_data()
    cols = list("abcde")
    pens = [2.0, 8.0, 30.0]
    fit = sp.shrinkage(d, "y", cols, method="lasso", penalty=pens, foldid="fold")
    assert fit.n_folds == 4
    same = sp.shrinkage(
        d, "y", cols, method="lasso", penalty=pens, foldid=d["fold"].to_numpy() + 10
    )
    np.testing.assert_allclose(fit.cv["mspe"], same.cv["mspe"], rtol=0, atol=0)
    sse = np.zeros(len(pens))
    for k in range(4):
        tr, te = d[d.fold != k], d[d.fold == k]
        mu, sd = tr[cols].mean(), tr[cols].std(ddof=1)
        for i, p in enumerate(pens):
            m = Lasso(alpha=p / (2 * len(tr)), tol=1e-14, max_iter=10**6)
            m.fit((tr[cols] - mu) / sd, tr["y"])
            pred = m.predict((te[cols] - mu) / sd)
            sse[i] += ((te["y"] - pred) ** 2).sum()
    # converged reference: the default cv_tol (duality gap 1e-6 of y'y)
    # leaves about 3e-8 relative here
    np.testing.assert_allclose(fit.cv["mspe"], sse / len(d), rtol=2e-7)
    tight = sp.shrinkage(
        d, "y", cols, method="lasso", penalty=pens, foldid="fold", cv_tol=1e-12
    )
    np.testing.assert_allclose(tight.cv["mspe"], sse / len(d), rtol=1e-10)


def test_shrinkage_foldid_errors():
    d = _shrink_data()
    with pytest.raises(MethodIncompatibility, match="single fold"):
        sp.shrinkage(d, "y", list("abc"), method="ridge", foldid=np.zeros(len(d)))
    with pytest.raises(MethodIncompatibility, match="entries"):
        sp.shrinkage(d, "y", list("abc"), method="ridge", foldid=[1, 2])
    with pytest.raises(MethodIncompatibility, match="cv_tol"):
        sp.shrinkage(d, "y", list("abc"), method="lasso", cv_tol=0.0)


# ---------------------------------------------------------------------------
# other:turrell:B9 -- the glmnet <-> scikit-learn conversion in the docstring
# ---------------------------------------------------------------------------


def test_glmnet_sklearn_conversion_in_docstring_holds():
    from sklearn.linear_model import ElasticNet, Ridge

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)) * [1, 2, 0.5, 3, 1]
    y = 3 * (X @ [1, -0.5, 0, 0.2, 0]) + 2 * rng.normal(size=200)
    cols = [f"x{j}" for j in range(5)]
    d = pd.DataFrame(X, columns=cols)
    d["y"] = y
    sdy = y.std()  # divisor n
    lam, al = 0.3, 0.5
    fit = sp.glmnet(d, "y", cols, alpha=al, lambda_=lam, cv=False, standardize=False)
    c = al + (1 - al) / sdy
    ref = ElasticNet(alpha=lam * c, l1_ratio=al / c, tol=1e-14, max_iter=10**6)
    ref.fit(X, y)
    np.testing.assert_allclose(np.asarray(fit.params), ref.coef_, atol=1e-7)
    ridge = sp.glmnet(d, "y", cols, alpha=0.0, lambda_=lam, cv=False, standardize=False)
    ref = Ridge(alpha=len(y) * lam / sdy).fit(X, y)
    np.testing.assert_allclose(np.asarray(ridge.params), ref.coef_, atol=1e-7)


# ---------------------------------------------------------------------------
# categorical:dogan:6 and causal:clarke:B2 -- pca with k > n, scores()
# ---------------------------------------------------------------------------


def test_pca_more_variables_than_rows():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(30, 40)), columns=[f"v{i}" for i in range(40)])
    res = sp.pca(X)
    assert res.rank == 29
    ev = res.eigenvalues["eigenvalue"].to_numpy()
    # identity: eigenvalues of the correlation matrix are the squared
    # singular values of the standardised data over n - 1
    Z = ((X - X.mean()) / X.std(ddof=1)).to_numpy()
    sv = np.linalg.svd(Z, compute_uv=False) ** 2 / 29
    np.testing.assert_allclose(ev[:30], sv, atol=1e-12)
    assert np.all(ev[29:] == 0.0)
    assert res.eigenvalues["proportion"].sum() == pytest.approx(1.0, rel=1e-12)


def test_pca_scores_default_to_estimation_sample():
    rng = np.random.default_rng(2)
    f = rng.normal(size=100)
    df = pd.DataFrame({f"x{j}": f + rng.normal(size=100) for j in range(3)})
    df.loc[3, "x1"] = np.nan
    res = sp.pca(df, n_components=2)
    s = res.scores()
    assert s.shape == (99, 2) and 3 not in s.index
    pd.testing.assert_frame_equal(s, res.scores(df).drop(index=3))
    # scores of the first component have variance equal to its eigenvalue
    assert s["Comp1"].var(ddof=1) == pytest.approx(
        res.eigenvalues["eigenvalue"].iloc[0], rel=1e-10
    )
    fa = sp.factor(df.dropna(), method="pcf", n_factors=1)
    pd.testing.assert_frame_equal(fa.scores(), fa.scores(df.dropna()))


def test_factor_still_needs_more_rows_than_variables():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(10, 12)), columns=[f"v{i}" for i in range(12)])
    with pytest.raises(sp.exceptions.DataInsufficient):
        sp.factor(X, method="pcf", n_factors=1)


# ---------------------------------------------------------------------------
# timeseries:ruppert-matteson:A4 -- several starts for ML factor analysis
# ---------------------------------------------------------------------------

# The correlation matrix of equityFunds[, 2:9] (Ruppert and Matteson,
# chapter 18), n = 1413, upper triangle by rows.
EQUITY_R = [
    0.414257300067966,
    0.277697586042765,
    0.264763179367436,
    0.308020460520852,
    0.430318420864275,
    0.279308228470902,
    0.204995397892204,
    0.401316317553131,
    0.293743549213243,
    0.43720706532658,
    0.640788592990083,
    0.340686749734791,
    0.36452927428874,
    0.365006607467202,
    0.241736475403351,
    0.414000099794014,
    0.206665809385158,
    0.303075843627305,
    0.171177327877554,
    0.282938097031795,
    0.163891558283046,
    0.166829082225365,
    0.4495407450569,
    0.263855761884351,
    0.326246501933593,
    0.770678567268588,
    0.367087686684485,
    0.198049043747451,
]


def _equity_like() -> pd.DataFrame:
    """Data whose sample correlation matrix is EQUITY_R exactly."""
    R = np.eye(8)
    R[np.triu_indices(8, 1)] = EQUITY_R
    R = R + R.T - np.eye(8)
    Z = np.random.default_rng(0).standard_normal((1413, 8))
    Z = Z - Z.mean(0)
    Z = Z @ np.linalg.inv(np.linalg.cholesky(np.cov(Z, rowvar=False))).T
    names = ["EASTEU", "LATAM", "CHINA", "INDIA", "ENERGY", "MINING", "GOLD", "WATER"]
    return pd.DataFrame(Z @ np.linalg.cholesky(R).T, columns=names)


def _discrepancy(df: pd.DataFrame, psi: np.ndarray, k: int) -> float:
    R = np.corrcoef(df.to_numpy(), rowvar=False)
    lam = np.sort(np.linalg.eigvalsh(R / np.sqrt(np.outer(psi, psi))))[::-1][k:]
    return float(np.sum(lam - np.log(lam) - 1))


def test_factor_ml_multistart_reaches_factanal_nstart_optimum():
    df = _equity_like()
    # R: factanal(d, 4, control = list(nstart = 20))
    #   objective 0.00836531052, uniquenesses .726409 .358364 .685632 .138231
    #   .696209 .132303 .005 .005
    fa = sp.factor(df, method="ml", n_factors=4, n_starts=20)
    psi = fa.uniqueness.to_numpy()
    assert _discrepancy(df, psi, 4) == pytest.approx(0.00836531052, rel=1e-8)
    np.testing.assert_allclose(
        psi,
        [0.726409, 0.358364, 0.685632, 0.138231, 0.696209, 0.132303, 0.005, 0.005],
        # the discrepancy is flat in INDIA's uniqueness near the optimum
        atol=5e-5,
    )
    assert fa.loglik == pytest.approx(-1413 / 2 * 0.00836531052, rel=1e-7)


def test_factor_ml_single_start_warns_at_heywood_case():
    df = _equity_like()
    # the default goes on to random starts and finds the better one
    best = sp.factor(df, method="ml", n_factors=4)
    assert best.n_starts == 20
    assert _discrepancy(df, best.uniqueness.to_numpy(), 4) == pytest.approx(
        0.00836531052, rel=1e-6
    )
    # R: factanal(d, 4): objective 0.01210788538 (the inferior local optimum)
    with pytest.warns(ConvergenceWarning, match="n_starts"):
        fa = sp.factor(df, method="ml", n_factors=4, n_starts=1)
    assert _discrepancy(df, fa.uniqueness.to_numpy(), 4) == pytest.approx(
        0.01210788538, rel=1e-6
    )
    with pytest.raises(MethodIncompatibility, match="n_starts"):
        sp.factor(df, method="ml", n_factors=4, n_starts=0)


# ---------------------------------------------------------------------------
# timeseries:ruppert-matteson:C2 / C3 -- nls weights= and **
# ---------------------------------------------------------------------------


def _nls_data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 40
    x = np.round(rng.uniform(1, 5, n), 3)
    w = np.round(rng.uniform(0.5, 3, n), 3)
    y = np.round(2 + 1.5 * x**0.7 + rng.normal(size=n) / np.sqrt(w), 3)
    return pd.DataFrame({"x": x, "y": y, "w": w})


def test_nls_weights_match_r_and_stata():
    d = _nls_data()
    fit = sp.nls("y ~ {a} + {b}*x^{c}", d, start={"c": 1}, weights="w")
    # R: nls(y ~ a + b*x^c, d, weights = w, control = nls.control(tol = 1e-7))
    #   R stops at relative offset 6e-8, so agreement is to about 1e-7
    np.testing.assert_allclose(
        fit.params,
        [3.30247969608764, 0.45238682674778, 1.28150248366493],
        rtol=1e-6,
    )
    # R: sqrt(diag(s2 * solve(t(J) %*% (w * J)))) with the analytic gradient
    #   J at R's estimate
    np.testing.assert_allclose(
        fit.std_errors,
        [1.00496544842026, 0.66280701043890, 0.78879303584276],
        rtol=1e-6,
    )
    # Stata 18: nl (y = {a} + {b}*x^{c=1}) [aw=w]
    #   e(rss) 23.579432238671, e(r2) 0.563050132153
    assert fit.diagnostics["Residual SS"] == pytest.approx(23.579432238671, rel=1e-9)
    assert fit.diagnostics["R-squared"] == pytest.approx(0.563050132153, rel=1e-9)
    # Stata 18: ... [aw=w], vce(robust): se 0.767244522708 0.546280214584
    #   0.648051344353; Stata's numerical derivatives move the fifth digit
    rob = sp.nls("y ~ {a} + {b}*x^{c}", d, start={"c": 1}, weights="w", vce="robust")
    np.testing.assert_allclose(
        rob.std_errors, [0.767244522708, 0.546280214584, 0.648051344353], rtol=1e-5
    )
    # scaling the weights changes nothing (analytic weights)
    scaled = sp.nls("y ~ {a} + {b}*x^{c}", d, start={"c": 1}, weights=7 * d["w"])
    np.testing.assert_allclose(scaled.params, fit.params, rtol=1e-9)
    np.testing.assert_allclose(scaled.std_errors, fit.std_errors, rtol=1e-8)
    # the residuals are those of the rows as given
    np.testing.assert_allclose(
        fit.data_info["residuals"],
        d["y"] - (fit.params["a"] + fit.params["b"] * d["x"] ** fit.params["c"]),
        atol=1e-10,
    )
    # sampling weights ask for the robust variance
    pw = sp.nls(
        "y ~ {a} + {b}*x^{c}", d, start={"c": 1}, weights="w", weights_as="sampling"
    )
    np.testing.assert_allclose(pw.std_errors, rob.std_errors, rtol=1e-12)


def test_nls_weights_edge_cases():
    d = _nls_data()
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        sp.nls("y ~ {a} + {b}*x", d, weights=-d["w"])
    with pytest.raises(MethodIncompatibility, match="weights"):
        sp.nls("y ~ {a} + {b}*x", d, weights=[1.0, 2.0])
    w = d["w"].copy()
    w.iloc[:5] = 0.0
    fit = sp.nls("y ~ {a} + {b}*x", d, weights=w)
    assert fit.data_info["nobs"] == len(d) - 5
    with pytest.raises(MethodIncompatibility, match="weight"):
        fit.predict(d, what="prediction")


def test_nls_python_power_operator():
    d = _nls_data()
    a = sp.nls("y ~ {a} + {b}*x^{c}", d, start={"c": 1})
    b = sp.nls("y ~ {a} + {b}*x**{c}", d, start={"c": 1})
    np.testing.assert_allclose(b.params, a.params, rtol=0, atol=0)
    with pytest.raises(MethodIncompatibility, match="chain"):
        sp.nls("y ~ {a} + x**{b}**2", d)
    with pytest.raises(MethodIncompatibility, match="mixes"):
        sp.nls("y ~ {a} + x**{b} + x^2", d)


# ---------------------------------------------------------------------------
# other:turrell:B8 -- factor controls in spec_curve
# ---------------------------------------------------------------------------


def test_spec_curve_factor_controls_match_stata():
    rng = np.random.default_rng(11)
    n = 50
    g = rng.choice([4, 6, 8], n)
    x = np.round(rng.normal(size=n) + 0.3 * g, 3)
    y = np.round(1 + 0.5 * x + 0.2 * (g == 6) - 0.4 * (g == 8) + rng.normal(size=n), 3)
    d = pd.DataFrame({"y": y, "x": x, "g": g})
    res = sp.spec_curve(
        d, y="y", x="x", controls=[[], ["C(g)"]], se_types=["nonrobust", "hc1"]
    )
    row = res.results_df.set_index(["controls", "se_type"])
    # Stata 18: regress y x i.g -> 0.397484347234 (se 0.189047868006);
    #   , vce(robust) -> se 0.158115276071
    assert row.loc[("C(g)", "nonrobust"), "estimate"] == pytest.approx(
        0.397484347234, rel=1e-10
    )
    assert row.loc[("C(g)", "nonrobust"), "se"] == pytest.approx(
        0.189047868006, rel=1e-10
    )
    assert row.loc[("C(g)", "hc1"), "se"] == pytest.approx(0.158115276071, rel=1e-10)


# ---------------------------------------------------------------------------
# categorical:dogan:11, panel:paccagnini:B2 -- the warning names sp.silence
# ---------------------------------------------------------------------------


def test_specification_search_warning_names_the_switch():
    sp.reset_spec_counter()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=["y_dec05", "a", "b", "c"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for t in range(25):
            sp.regress("y_dec05 ~ a + b + c", data=X.iloc[: 100 + t])
    texts = [str(w.message) for w in rec if "distinct specifications" in str(w.message)]
    assert texts
    assert all("sp.silence('specification_search')" in t for t in texts)
    sp.reset_spec_counter()
