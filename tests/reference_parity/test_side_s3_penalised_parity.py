"""Stata side of ``sp.glmnet``, ``sp.lasso_select``, ``sp.ridge``,
``sp.shrinkage`` and ``sp.best_subset``, first compared with R.

Reference: official ``elasticnet`` / ``lasso`` / ``pca`` of Stata 18,
``lasso2`` and ``cvlasso`` (lassopack), ``ridgereg`` and ``vselect`` from SSC.
``_fixtures/_generate_side_s3_penalised.do`` writes the fixture.

The same penalty is written four ways:

* ``lasso2`` states it on the sum of squares: ``RSS + lambda sum|b| +
  lambda/2 sum b^2`` on predictors with a divisor-n standard deviation, so
  ``sp.ridge(lambda_=l)`` is ``lambda(2 l)``, ``sp.lasso_select`` is
  ``lambda / (2 n)``, and ``sp.shrinkage`` (divisor n - 1) carries
  ``n / (n - 1)`` or its root;
* ``lasso2, lglmnet`` is ``sp.glmnet``;
* official ``elasticnet`` leaves the outcome in its units in the ridge part,
  ``sp.glmnet(standardize_response=False)``;
* ``ridgereg`` adds ``k`` to a correlation matrix: ``lambda_ = n k``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s3_penalised_Stata.csv", index_col="key")["value"]


def mat(key):
    s = S[S.index.str.startswith(key + ".")]
    at = [tuple(map(int, k[len(key) + 1 :].split("."))) for k in s.index]
    out = np.full(np.max(at, axis=0), np.nan)
    for (i, j), v in zip(at, s):
        out[i - 1, j - 1] = v
    return out


def named(key):
    s = S[S.index.str.startswith(key + ".")]
    return pd.Series(s.to_numpy(), [k[len(key) + 1 :] for k in s.index])


def close(ours, ref, rtol=1e-6, atol=1e-8):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def read(name):
    d = pd.read_csv(FIX / f"{name}.csv")
    return d, [c for c in d if c[0] in "Xxw" and c[1:].isdigit()]


@pytest.mark.parametrize("alpha", [1, 0.5, 0])
@pytest.mark.parametrize("design", ["tall", "wide"])
def test_glmnet_matches_lasso2_and_cvlasso(design, alpha):
    d, x = read(f"glmnet_{design}")
    t = int(10 * alpha)
    fit = sp.glmnet(d, "y", x, alpha=alpha, lambda_=[1, 0.3, 0.05], cv=False)
    ref = mat(f"{design}.a{t}")
    ours, ref = fit.coefficients.to_numpy(), np.c_[ref[:, -1], ref[:, :-1]]
    if design == "tall":
        close(ours, ref)
    else:  # 40 rows, 60 columns: both sides iterate and stop 1e-7 apart, which
        # is not small beside a coefficient of 1e-3
        assert np.abs(ours - ref).max() < 1e-6
    fit = sp.glmnet(
        d, "y", x, alpha=alpha, lambda_=[1, 0.3, 0.15, 0.05], foldid="foldid"
    )
    close(fit.cv["cvm"], mat(f"{design}.cvm{t}")[:, 0])
    close(fit.cv["cvsd"], mat(f"{design}.cvsd{t}")[:, 0])
    # cvlasso ran at 5/4 of these penalties, see the generator
    close(fit.lambda_min, S[f"{design}.lopt{t}"] * 0.8)
    close(fit.lambda_1se, S[f"{design}.lse{t}"] * 0.8)


@pytest.mark.parametrize(
    "key, family, alpha, fixed",
    [
        ("linear10", "gaussian", 1, False),
        ("linear5", "gaussian", 0.5, False),
        ("fixed5", "gaussian", 0.5, True),
        ("logit10", "binomial", 1, False),
        ("logit5", "binomial", 0.5, False),
        ("logitfixed5", "binomial", 0.5, True),
    ],
)
def test_glmnet_matches_official_elasticnet(key, family, alpha, fixed):
    d, x = read("glmnet_" + ("tall" if family == "gaussian" else "binomial"))
    knots = mat(f"{key}.knots")  # id, lambda, nonzero, deviance ratio
    fit = sp.glmnet(
        d,
        "y",
        x,
        alpha=alpha,
        lambda_=knots[:, 1].tolist(),
        family=family,
        penalty_factor=[0] + [1] * (len(x) - 1) if fixed else None,
        cv=False,
        standardize_response=False,
    )
    close(fit.path["dev_ratio"], knots[:, 3])
    for i in (2, 4, 5):
        ref = named(f"{key}.b{i}")
        got = fit.coefficients.iloc[i - 1]
        close(got.to_numpy()[1:], ref.reindex(x).fillna(0))
        close(got.iloc[0], ref["_cons"])


FOLDS = {"tall": ("shrinkage", 6, 42), "wide": ("lasso_select_wide", 5, 7)}


@pytest.mark.parametrize("design", ["tall", "wide"])
def test_lasso_select_matches_lasso2_cvlasso_and_lasso(design):
    name, k, seed = FOLDS[design]
    d, x = read(name)
    n, key = len(d), f"sel.{design}"

    def fit(method):
        return sp.lasso_select(
            d, "y", x, method=method, n_folds=k, seed=seed, verbose=False
        )

    bic = fit("bic")
    lam = np.asarray(bic.lasso_path["lambdas"])
    close(lam, mat(f"{key}.lambdas")[:, 0] / (2 * n))
    hist = pd.DataFrame(bic.history)
    close(hist["rss"], mat(f"{key}.rss")[:, 0])
    close(hist["n_selected"], mat(f"{key}.s")[:, 0])
    # official lasso, selection(bic): penalty and coefficients
    ref = named(f"{key}.bic.b")
    close(bic.lasso_path["lambda_best"], S[f"{key}.bic.lambda"])
    assert set(bic.selected) == set(ref.index) - {"_cons"}
    close([bic.coefficients[j] for j in ref.index], ref)
    path = bic.lasso_path["coef_paths"]
    for i in (10, 40, 70):
        got = [path[j][i - 1] for j in x]
        close(got, mat(f"{key}.path{i}")[0, :-1])
    for method in ("bic", "aic", "aicc"):
        best = fit(method).lasso_path["lambda_best"]
        close(best, S[f"{key}.l2{method}"] / (2 * n))
    cv = fit("cv").lasso_path
    close(cv["cv_mse"], mat(f"{key}.cvm")[:, 0])
    close(cv["lambda_best"], S[f"{key}.lopt"] / (2 * n))


def test_ridge_matches_lasso2_and_ridgereg():
    d, x = read("shrinkage")
    order = [*x, "Intercept"]
    for lam in (1, 10, 100):
        got = sp.ridge(data=d, y="y", x=x, lambda_=lam).params[order]
        close(got, mat(f"ridge.l2_{lam}")[0])
    for k in (1, 10, 50):
        got = sp.ridge(data=d, y="y", x=x, lambda_=len(d) * k / 100).params[order]
        close(got, mat(f"ridge.kr{k}")[0])


@pytest.mark.parametrize("penalty", [5.0, 50.0, 200.0])
@pytest.mark.parametrize("method", ["lasso", "ridge"])
def test_shrinkage_matches_lasso2(method, penalty):
    d, x = read("shrinkage")
    key = f"{method}{penalty:g}"
    fit = sp.shrinkage(d, "y", x, method=method, penalty=penalty)
    close(fit.params / d[x].std().to_numpy(), mat(f"shr.{key}")[0, :-1])
    # two penalties, so that the cross-validation table is filled
    cv = sp.shrinkage(
        d, "y", x, method=method, penalty=[penalty, 1000.0], foldid="fold", cv_tol=1e-11
    ).cv.set_index("penalty")
    close(cv.loc[penalty, "mspe"], S[f"shr.cv{key}"])


def test_shrinkage_components_match_pca_and_regress():
    d, x = read("shrinkage")
    for m in range(1, 9):
        fit = sp.shrinkage(d, "y", x, method="pcr", n_components=m)
        close(fit.params, mat(f"shr.pcr{m}")[0])
    cv = sp.shrinkage(d, "y", x, method="pcr", foldid="fold").cv
    close(cv["mspe"], [S[f"shr.cvpcr{m}"] for m in range(1, 9)])


@pytest.mark.parametrize("case", ["all", "fix", "low"])
def test_best_subset_matches_vselect(case):
    d, x = read("glmnet_low" if case == "low" else "shrinkage")
    force = ["x1"] if case == "fix" else None
    x = [c for c in x if not force or c != "x1"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.best_subset(d, "y", x, force=force)
    # k, RSS, adjusted R2, Cp, AIC, AICc, BIC
    info = mat(f"best.{case}.info")
    names = ["rss", "adj_r_squared", "cp", "aic", "bic"]
    close(fit.history[names], info[:, [1, 2, 3, 4, 6]])
    for k, ours in enumerate(fit.history["variables"], 1):
        theirs = set(named(f"best.{case}.{k}").index) | set(force or [])
        assert set(ours) | set(force or []) == theirs
