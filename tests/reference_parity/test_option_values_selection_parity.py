"""Option values of the penalised models.

* ``sp.gamma_lasso`` and ``sp.dmr`` at ``gamma=0`` (the lasso) against R
  ``glmnet`` run to convergence: information criteria, path length,
  ``standardize=False``, unpenalised predictors, penalty factors, given
  penalties, and the offset of the distributed multinomial.
* ``sp.glmnet(rule='aic' | 'aicc' | 'bic', n_lambda=)`` against the criteria
  computed from ``glmnet``'s own path.
* ``sp.lasso_linear(n_lambda=, stop=, lambda_min_ratio=)`` against Stata 18
  ``lasso linear, grid() stop()``.

Generators: ``_fixtures/_generate_option_values_selection_{R.R,Stata.do}``.
"""

from __future__ import annotations

import json
import pathlib
from functools import lru_cache
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
X = [f"x{j}" for j in range(1, 11)]
COUNTS = [f"c{j}" for j in range(1, 7)]
OUTCOME = {"gaussian": "yg", "binomial": "yb", "poisson": "yp"}
VARIANTS: Dict[str, Dict[str, Any]] = {
    "plain": {},
    "short": {"n_lambda": 23},
    "raw": {"standardize": False},
    "free": {"free": ["x2", "x7"]},
    "factor": {"penalty_factor": [1, 2, 0.5, 1, 1, 3, 1, 0.2, 1, 1]},
}


@lru_cache(maxsize=None)
def _r() -> Dict[str, Any]:
    path = _FIX / "option_values_selection_R.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _data() -> pd.DataFrame:
    return pd.read_csv(_FIX / "penalised_R_data.csv", encoding="utf-8")


def _same(intercept, slopes, ref) -> None:
    want = np.r_[ref["intercept"], ref["beta"]]
    got = np.r_[intercept, slopes]
    # zeros are exact on both sides; the scale is that of the fit
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.abs(got - want).max() < 1e-9 * np.abs(want).max()


@pytest.mark.parametrize("rule", ["aic", "aicc", "bic"])
@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("family", sorted(OUTCOME))
def test_gamma_lasso_at_zero_is_the_lasso(family: str, variant: str, rule: str) -> None:
    ref = _r()[family][variant]
    fit = sp.gamma_lasso(
        _data(), OUTCOME[family], X, family=family, select=rule, **VARIANTS[variant]
    )
    assert len(fit.path) == ref["n_lambda"]
    assert fit.path["lambda"].iloc[0] == pytest.approx(ref["lambda_max"], rel=1e-10)
    assert fit.penalty == pytest.approx(ref[rule]["lambda"], rel=1e-10)
    _same(fit.intercept, fit.params, ref[rule])


@pytest.mark.parametrize("family", sorted(OUTCOME))
def test_given_penalties(family: str) -> None:
    grid = [0.3, 0.1, 0.03]
    for stop, ref in zip((1, 2, 3), _r()[family]["given"]):
        fit = sp.gamma_lasso(
            _data(), OUTCOME[family], X, family=family, lambda_=grid[:stop]
        )
        last = fit.coefficients.iloc[-1]
        want = np.r_[ref["intercept"], ref["beta"]]
        assert np.abs(last[["intercept", *X]] - want).max() < 1e-9 * np.abs(want).max()


@pytest.mark.parametrize("rule", ["aic", "aicc", "bic"])
@pytest.mark.parametrize("variant", ["plain", "short", "raw", "free"])
def test_distributed_multinomial(variant: str, rule: str) -> None:
    fit = sp.dmr(_data(), COUNTS, X, select=rule, **VARIANTS[variant])
    slopes = fit.params.loc[X] if X[0] in fit.params.index else fit.params[X].T
    for name, ref in zip(COUNTS, _r()["dmr"]):
        assert fit.penalty[name] == pytest.approx(
            ref[variant][rule]["lambda"], rel=1e-9
        )
        _same(fit.intercept[name], slopes[name], ref[variant][rule])


@pytest.mark.parametrize("rule", ["aic", "aicc", "bic"])
@pytest.mark.parametrize("n_lambda", [100, 23])
@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_glmnet_information_criteria(family: str, n_lambda: int, rule: str) -> None:
    ref = _r()["own"][f"{family}_{n_lambda}"]
    fit = sp.glmnet(
        _data(), OUTCOME[family], X, family=family, rule=rule, n_lambda=n_lambda
    )
    assert len(fit.path) == ref["n_lambda"]
    assert fit.path["lambda"].iloc[-1] == pytest.approx(ref["last"], rel=1e-10)
    assert fit.penalty == pytest.approx(ref[rule]["lambda"], rel=1e-10)
    _same(fit.intercept, fit.params, ref[rule])


_GRIDS: Dict[str, Dict[str, Any]] = {
    "bic1": {"n_lambda": 30},
    "bic2": {"n_lambda": 30, "lambda_min_ratio": 0.01},
    "bic3": {"stop": 0.01},
    "bic4": {"stop": 0.0},
    "bic5": {"n_lambda": 12, "stop": 0.001},
}


@pytest.mark.parametrize("key", sorted(_GRIDS))
def test_lasso_linear_grid_and_stop(key: str) -> None:
    table = pd.read_csv(
        _FIX / "option_values_selection_Stata.csv",
        encoding="utf-8",
        skipinitialspace=True,
    ).set_index(["key", "name"])["value"][key]
    d = pd.read_csv(_FIX / "stata_lasso_a.csv", encoding="utf-8")
    x = [c for c in d if c.startswith("x")]
    grid = sp.lasso_linear(d, "y", x, selection="none", **_GRIDS[key])
    assert len(grid.path) == int(table["grid"])
    np.testing.assert_allclose(grid.path["lambda"].iloc[-1], table["last"], rtol=1e-9)
    fit = sp.lasso_linear(d, "y", x, selection="bic", **_GRIDS[key])
    np.testing.assert_allclose(fit.penalty, table["lambda"], rtol=1e-9)
    np.testing.assert_allclose(fit.path["bic"].min(), table["bic_min"], rtol=1e-9)
    want = {k[2:]: v for k, v in table.items() if k.startswith("b:")}
    names = {"_cons": "Intercept"}
    got = [fit.params.get(names.get(k, k), 0.0) for k in want]
    # Stata's coordinate descent stops 2e-7 of the largest coefficient short
    np.testing.assert_allclose(
        got, list(want.values()), rtol=0, atol=1e-6 * max(map(abs, want.values()))
    )


def test_lasso_select_on_a_short_grid() -> None:
    ref = _r()["gaussian"]["short"]["bic"]
    fit = sp.lasso_select(
        _data(), "yg", X, method="bic", n_lambda=23, eps=0.01, verbose=False
    )
    assert len(fit.lasso_path["lambdas"]) == 23
    assert fit.lasso_path["lambda_best"] == pytest.approx(ref["lambda"], rel=1e-10)
    slopes = [fit.coefficients.get(name, 0.0) for name in X]
    _same(fit.coefficients["_cons"], slopes, ref)


def test_shrinkage_shuffle_only_draws_the_folds() -> None:
    """Given the drawn folds as ``foldid=`` the numbers are the same, and the
    fit at a given penalty does not depend on them."""
    d = _data()
    kwargs = {"method": "ridge", "n_folds": 4}
    grid = [1.0, 5.0, 25.0]
    random = sp.shrinkage(d, "yg", X, penalty=grid, shuffle=True, seed=3, **kwargs)
    order = np.random.default_rng(3).permutation(len(d))
    labels = np.empty(len(d), dtype=int)
    for k, rows in enumerate(np.array_split(order, 4)):
        labels[rows] = k
    given = sp.shrinkage(d, "yg", X, method="ridge", penalty=grid, foldid=labels)
    np.testing.assert_allclose(random.cv_rmspe, given.cv_rmspe, rtol=1e-12)
    np.testing.assert_allclose(random.params, given.params, rtol=1e-12)
    one = sp.shrinkage(d, "yg", X, penalty=5.0, shuffle=True, seed=3, **kwargs)
    two = sp.shrinkage(d, "yg", X, penalty=5.0, **kwargs)
    np.testing.assert_array_equal(one.params, two.params)
