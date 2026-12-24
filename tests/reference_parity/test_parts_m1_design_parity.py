"""Options of design, resampling and prediction functions against R.

Reference: ``_fixtures/_generate_parts_m1_design.R`` on
``parts_m1_misc.csv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "parts_m1_misc.csv")


@pytest.fixture(scope="module")
def ref():
    text = (FIX / "parts_m1_design_R.json").read_text(encoding="utf-8")
    return json.loads(text)


def close(value, reference, rtol=1e-9, atol=1e-12):
    np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol)


def test_cortab_on_an_unbalanced_panel_matches_plm(data, ref):
    d = data[~((data["id"] % 3 == 0) & (data["t"] < 4))]
    d = d[~((d["id"] == 5) & d["t"].isin([6, 7, 8]))]
    d = d.assign(g=np.searchsorted([7, 14], d["id"], side="right"))
    table = sp.cortab(d, "y", id="id", time="t", group="g").to_numpy()
    # plm fills the lower triangle
    want = [ref["cortab"][i][j] for i, j in zip(*np.tril_indices(3))]
    close(table[np.tril_indices(3)], want, 1e-11)


def test_bootstrap_t_interval_from_given_replicates(data, ref):
    want = ref["boot"]

    def mean_se(d):
        return d["yout"].mean(), np.sqrt(d["yout"].var() / len(d))

    kw = dict(indices=np.array(want["indices"]), alpha=0.10)
    d = data[:25]
    fit = sp.bootstrap(d, mean_se, ci_method="studentized", quantile_type=6, **kw)
    close([fit.ci_lower, fit.ci_upper], want["stud"], 1e-11)  # boot.ci(type = "stud")
    fit = sp.bootstrap(d, mean_se, ci_method="studentized", **kw)
    close(
        [fit.ci_lower, fit.ci_upper], want["stud7"], 1e-11
    )  # quantile(type = 7), as rsample::int_t
    fit = sp.bootstrap(d, lambda f: f["yout"].mean(), quantile_type=6, **kw)
    close([fit.ci_lower, fit.ci_upper], want["perc"], 1e-11)
    vector = sp.bootstrap(d, lambda f: f[["yout", "y"]].mean(), quantile_type=6, **kw)
    table = vector.model_info["percentile_ci"]
    close(table.loc["yout"], want["perc"], 1e-11)
    # a statistic returned as an array of length one is a scalar
    one = sp.bootstrap(d, lambda f: f[["yout"]].mean().to_numpy(), **kw)
    close(one.boot_distribution, fit.boot_distribution, 1e-15)


def test_bandit_allocation_with_a_floor_matches_r(data, ref):
    want = ref["bandit"]
    close(sp.bandit_allocate(data, "y", "arm"), want["p"], 1e-8)
    p = sp.bandit_allocate(data, "y", "arm", prob_floor=0.2)
    close(p, want["floor"], 1e-8)
    p = sp.bandit_allocate(data, "y", "arm", prob_floor=0.05)
    close(p, want["floor_small"], 1e-8)


def test_bandit_floor_when_one_arm_pushes_another_below_it(ref):
    from statspai.experimental.adaptive import _apply_floor

    p = _apply_floor(np.array([0.5, 0.449, 0.051, 0.0]), 0.05)
    close(p, ref["bandit"]["chain"], 1e-12)
    assert p.min() >= 0.05 - 1e-15 and p.sum() == pytest.approx(1, abs=1e-15)


def test_bandit_min_pulls_serves_the_short_arms_first(data):
    # a stated rule, not an estimate: equal shares among the short arms
    d = pd.concat([data[data["arm"] == 1][:5], data[data["arm"] == 2][:1]])
    p = sp.bandit_allocate(d, "y", "arm", arms=[1, 2, 3], min_pulls=2)
    assert p.tolist() == [0, 0.5, 0.5]
    p = sp.bandit_allocate(d, "y", "arm", arms=[1, 2, 3], min_pulls=2, prob_floor=0.1)
    close(p, [0.1, 0.45, 0.45], 1e-15)


def test_mixture_design_with_lower_bounds_matches_mixexp(ref):
    fit = sp.mixture_design(3, "simplex_lattice", degree=3, lower=[0.1, 0.25, 0.05])
    ours = fit.design.iloc[:, -3:].to_numpy(dtype=float)
    want = np.array(ref["mixture"])

    def ordered(m):
        return m[np.lexsort(np.round(m, 9).T)]

    close(ordered(ours), ordered(want), 1e-12)


def test_switchback_with_a_biased_coin_matches_enumerated_exposures(ref):
    want = ref["switchback"]
    d = pd.DataFrame({"y": want["y"], "w": want["w"]})
    fit = sp.switchback(d, "y", "w", m=1, design=3, p=0.3, n_draws=0)
    close(fit.estimate, want["estimate"], 1e-12)


def test_black_litterman_market_prior_matches_blcop(data, ref):
    S = data[["y", "x1", "x2"]].cov()
    fit = sp.black_litterman(
        S,
        [[1, -1, 0]],
        [0.1],
        market_weights=[0.5, 0.3, 0.2],
        risk_aversion=2.5,
        view_cov=[0.25],
    )
    close(fit.prior_mean, ref["bl"]["prior"], 1e-12)
    close(fit.mean, ref["bl"]["mean"], 1e-11)


def test_entropy_pooling_partial_confidence(data, ref):
    d = data[["x1"]][:60]
    fit = sp.entropy_pooling(d, ["x1 == 0.4"], confidence=0.7)
    close(fit.probabilities, ref["ep"]["p"], 1e-9)


def test_cosine_kernel_is_r_optcosine(data, ref):
    # density() bins the data; on 2^19 points the error of that is about 1e-9
    grid = np.array(ref["kde"]["x"])
    fit = sp.kdensity(data, "y", bandwidth=0.8, kernel="cosine", grid=grid)
    close(fit.density, ref["kde"]["y"], 1e-7, 1e-9)


def test_pca_with_more_variables_than_rows_matches_prcomp(data, ref):
    names = ["x1", "x2", "y", "xneg", "yfp", "yout", "xout", "q", "yth", "yneg"]
    fit = sp.pca(data[:6], names)
    values = np.asarray(fit.eigenvalues["eigenvalue"], dtype=float)
    close(values[:5], ref["pca"]["values"][:5], 1e-12)
    assert np.abs(values[5:]).max(initial=0) < 1e-12 and fit.rank == 5
    ours = fit.loadings.to_numpy()[:, :5]
    want = np.array(ref["pca"]["loadings"])
    close(ours * np.sign((ours * want).sum(axis=0)), want, 1e-10)


def test_mallows_weights_with_another_variance_estimate(data, ref):
    formulas = ["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + xneg", "y ~ x1 + q + xneg"]
    fit = sp.model_average(formulas, data, method="mma", sigma2_model=1)
    close(fit.weights, ref["mma"]["weights"], 1e-8, 1e-12)
    default = sp.model_average(formulas, data, method="mma")
    assert np.abs(default.weights - fit.weights).max() > 1e-6


def test_shrinkage_without_standardising_matches_glmnet_and_the_closed_form(data, ref):
    want = ref["shrink"]
    x = ["x1", "x2", "xneg", "q", "big"]
    d = data.assign(big=want["big"])
    lasso = sp.shrinkage(d, "y", x, "lasso", penalty=60, standardize=False)
    close(lasso.params, want["lasso"][1:], 1e-6, 1e-7)
    # our intercept belongs to the centred predictors
    shift = float((d[x].mean() * lasso.params).sum())
    close(lasso.intercept - shift, want["lasso"][0], 1e-6)
    ridge = sp.shrinkage(d, "y", x, "ridge", penalty=60, standardize=False)
    close(ridge.params, want["ridge"], 1e-9)


def test_lasso_default_grid_is_the_glmnet_path(data, ref):
    # lambda of glmnet is on RSS / (2 n) with divisor-n scaling
    want, n = ref["shrink"], len(data)
    x = ["x1", "x2", "xneg", "q", "big"]
    d = data.assign(big=want["big"])
    grid = sp.shrinkage(d, "y", x, "lasso").cv["penalty"]
    scale = 2 * n * np.sqrt((n - 1) / n)
    close(np.sort(grid), np.sort(np.array(want["grid_std"]) * scale), 1e-11)
    grid = sp.shrinkage(d, "y", x, "lasso", standardize=False).cv["penalty"]
    close(np.sort(grid), np.sort(np.array(want["grid_raw"]) * 2 * n), 1e-11)
