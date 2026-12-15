"""sp.gamma_lasso, sp.dmr and the newer options of sp.glmnet against R.

Reference: gamlr 1.13.9, distrom 1.0.2, textir 2.0.5, glmnet 4.1.10 on the
same CSV (``_fixtures/_generate_penalised_R.R``). The R fits run at a
convergence threshold of 1e-16 of the null deviance, which leaves the
coefficients good to about 1e-8 (gamlr) and 1e-7 (multinomial glmnet, whose
quadratic approximation converges linearly); the tolerances are those.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = [f"x{j}" for j in range(1, 11)]
COUNTS = [f"c{j}" for j in range(1, 7)]
OUTCOME = {"gaussian": "yg", "binomial": "yb", "poisson": "yp"}
PICK = np.array([1, 4, 9, 16, 25]) - 1


@lru_cache(maxsize=1)
def _ref():
    return json.loads((FIX / "penalised_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "penalised_R_data.csv")


@pytest.mark.parametrize("family", list(OUTCOME))
@pytest.mark.parametrize("gamma", [0, 2, 10])
def test_gamma_lasso_matches_gamlr(data, family, gamma):
    ref = _ref()[f"gamlr_{family}_{gamma}"]
    fit = sp.gamma_lasso(
        data, OUTCOME[family], X, gamma=gamma, family=family, n_lambda=25
    )
    path = fit.path
    np.testing.assert_allclose(path["lambda"], ref["lambda"], rtol=1e-10)
    np.testing.assert_allclose(path["df"], ref["df"], rtol=1e-7)
    np.testing.assert_allclose(path["deviance"], ref["deviance"], rtol=1e-8)
    # n log(RSS / n) passes through zero: the deviance tolerance times n
    np.testing.assert_allclose(path["aicc"], ref["aicc"], rtol=1e-8, atol=2e-7)
    np.testing.assert_allclose(path["bic"], ref["bic"], rtol=1e-8, atol=2e-7)
    table = fit.coefficients.iloc[PICK]
    np.testing.assert_allclose(table["intercept"], ref["a0"], atol=5e-8)
    np.testing.assert_allclose(table[X].T, ref["beta"], atol=5e-8)
    np.testing.assert_allclose(fit.coef(), ref["coef"], atol=5e-8)


@pytest.mark.parametrize("family", list(OUTCOME))
@pytest.mark.parametrize("gamma", [0, 2, 10])
def test_cross_validation_matches_cv_gamlr(data, family, gamma):
    ref = _ref()[f"gamlr_{family}_{gamma}"]
    fit = sp.gamma_lasso(
        data,
        OUTCOME[family],
        X,
        gamma=gamma,
        family=family,
        n_lambda=25,
        select="min",
        foldid="fold",
    )
    np.testing.assert_allclose(fit.path["cvm"], ref["cvm"], rtol=1e-7)
    np.testing.assert_allclose(fit.path["cvsd"], ref["cvs"], rtol=1e-7)
    assert fit._row("min") + 1 == ref["seg_min"]
    assert fit._row("1se") + 1 == ref["seg_1se"]


@pytest.mark.parametrize("gamma", [0, 1])
def test_dmr_matches_distrom_and_srproj(data, gamma):
    ref = _ref()[f"dmr_{gamma}"]
    fit = sp.dmr(data, COUNTS, X, gamma=gamma)
    np.testing.assert_allclose(fit.coef().T, ref["coef"], atol=2e-8)
    np.testing.assert_allclose(fit.predict(data.head(3)), ref["prob"], atol=1e-8)
    # textir::srproj: one column per covariate, then the row total
    np.testing.assert_allclose(fit.project(data.head(5)), ref["srproj"], atol=1e-8)


def test_dmr_bins_and_factor_match_distrom(data):
    binned = sp.dmr(data, COUNTS, ["x1", "x9"], bins=5)
    assert binned.n_cells == 10
    np.testing.assert_allclose(binned.coef().T, _ref()["dmr_bins"]["coef"], atol=2e-8)
    factor = sp.dmr(data, "y4", X[:4])
    np.testing.assert_allclose(factor.coef().T, _ref()["dmr_factor"]["coef"], atol=2e-8)


@pytest.mark.parametrize("K", [3, 4])
@pytest.mark.parametrize("kind", ["ungrouped", "grouped"])
@pytest.mark.parametrize("alpha", [1, 0.5])
def test_multinomial_matches_glmnet(data, K, kind, alpha):
    ref = _ref()[f"multinomial_{K}_{kind}_{alpha}"]
    fit = sp.glmnet(
        data,
        f"y{K}",
        X,
        family="multinomial",
        type_multinomial=kind,
        alpha=alpha,
        cv=False,
    )
    assert len(fit.path) == len(ref["lambda"])  # same early stop
    np.testing.assert_allclose(fit.path["lambda"], ref["lambda"], rtol=1e-10)
    np.testing.assert_allclose(fit.path["dev_ratio"], ref["dev"], atol=1e-8)
    assert fit.path["df"].tolist() == ref["df"]
    for row, s in enumerate(ref["segments"]):
        b = fit.coef(fit.path["lambda"].iloc[s - 1])
        np.testing.assert_allclose(b["intercept"], ref["a0"][row], atol=1e-7)
        for k in range(K):
            want = np.array(ref["beta"][str(k + 1)])[:, row]
            np.testing.assert_allclose(b[X].iloc[k], want, atol=5e-7)


@pytest.mark.parametrize("kind,alpha", [("ungrouped", 1), ("grouped", 0.5)])
def test_multinomial_cv_matches_cv_glmnet(data, kind, alpha):
    ref = _ref()[f"multinomial_3_{kind}_{alpha}"]
    fit = sp.glmnet(
        data,
        "y3",
        X,
        family="multinomial",
        type_multinomial=kind,
        alpha=alpha,
        foldid="fold",
    )
    np.testing.assert_allclose(fit.cv["cvm"], ref["cvm"], rtol=5e-7)
    # a standard error of five fold means: the same absolute gap weighs more
    np.testing.assert_allclose(fit.cv["cvsd"], ref["cvsd"], rtol=5e-6)
    assert fit.lambda_min == pytest.approx(ref["lambda_min"], rel=1e-10)
    assert fit.lambda_1se == pytest.approx(ref["lambda_1se"], rel=1e-10)


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
@pytest.mark.parametrize("alpha", [1, 0.5])
def test_sparse_matrix_matches_glmnet(data, family, alpha):
    ref = _ref()[f"sparse_{family}_{alpha}"]
    fit = sp.glmnet(
        sparse.csr_matrix(data[X]),
        data[OUTCOME[family]].to_numpy(),
        X,
        family=family,
        alpha=alpha,
        foldid=data["fold"].to_numpy(),
    )
    np.testing.assert_allclose(fit.path["lambda"], ref["lambda"], rtol=1e-10)
    rows = np.array(ref["segments"]) - 1
    np.testing.assert_allclose(fit.coefficients[X].iloc[rows].T, ref["beta"], atol=5e-8)
    np.testing.assert_allclose(fit.cv["cvm"], ref["cvm"], rtol=1e-7)
    assert fit.lambda_min == pytest.approx(ref["lambda_min"], rel=1e-10)
    assert fit.lambda_1se == pytest.approx(ref["lambda_1se"], rel=1e-10)
