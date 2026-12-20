"""Choice, demand and MR estimators do not depend on the units of the data.

Factors are powers of two. They scale a floating point number exactly, so a
difference in the result is a dependence on units and not rounding.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FACTORS = (2.0**10, 2.0**-10, 2.0**17, 2.0**-17)


@pytest.fixture(scope="module")
def choices():
    rng = np.random.default_rng(0)
    taste = rng.normal(1.2, 0.6, 80)
    rows = []
    for person in range(80):
        for t in range(3):
            price, quality = rng.uniform(0.5, 2, 3), rng.uniform(0, 3, 3)
            u = -price + taste[person] * quality + rng.gumbel(0, 1, 3)
            for j in range(3):
                rows.append(
                    (person, person * 3 + t, j, price[j], quality[j], j == u.argmax())
                )
    names = ["person", "sit", "alt", "price", "quality", "chosen"]
    frame = pd.DataFrame(rows, columns=names)
    return frame.assign(chosen=frame["chosen"].astype(float))


def _mixlogit(data, **kw):
    return sp.mixlogit(
        data,
        y="chosen",
        alt="alt",
        chid="sit",
        panel_id="person",
        n_draws=50,
        maxiter=100,
        **kw,
    )


@pytest.mark.parametrize("c", FACTORS)
@pytest.mark.parametrize("column", ["quality", "price"])
def test_mixlogit_covariate_units(choices, column, c):
    spec = dict(x_fixed=["price"], x_random=["quality"])
    base = _mixlogit(choices, **spec)
    moved = _mixlogit(choices.assign(**{column: choices[column] * c}), **spec)
    back = np.array([c if column in n else 1.0 for n in base.params.index])
    # 1e-7: the search stops on the score, the standard errors come from
    # differences of it
    np.testing.assert_allclose(moved.params * back, base.params, rtol=1e-7)
    np.testing.assert_allclose(moved.std_errors * back, base.std_errors, rtol=1e-6)
    assert moved.diagnostics["log_likelihood"] == pytest.approx(
        base.diagnostics["log_likelihood"], rel=1e-12
    )


def test_mixlogit_lognormal_mean_shifts_by_the_log(choices):
    """``exp(m + s z) x`` is unchanged when x goes to c x and m to m - log c."""
    c = 2.0**10
    spec = dict(
        x_fixed=["price"], x_random=["quality"], random_dist={"quality": "lognormal"}
    )
    base = _mixlogit(choices, **spec)
    moved = _mixlogit(choices.assign(quality=choices["quality"] * c), **spec)
    assert moved.params["mean_quality"] + np.log(c) == pytest.approx(
        base.params["mean_quality"], abs=1e-6
    )
    assert moved.params["sd_quality"] == pytest.approx(
        base.params["sd_quality"], rel=1e-5
    )
    np.testing.assert_allclose(moved.std_errors, base.std_errors, rtol=1e-5)


def test_mixlogit_correlated_cholesky_units(choices):
    c = 2.0**10
    spec = dict(x_random=["price", "quality"], correlated=True)
    base = _mixlogit(choices, **spec)
    moved = _mixlogit(choices.assign(quality=choices["quality"] * c), **spec)
    # row 1 of the factor belongs to quality
    rows = ("mean_quality", "L[1,0]", "L[1,1]")
    back = np.array([c if n in rows else 1.0 for n in base.params.index])
    np.testing.assert_allclose(moved.params * back, base.params, rtol=1e-5, atol=1e-6)


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(1)
    rows = []
    for m in range(60):
        x, xi = rng.uniform(0, 2, 5), rng.normal(0, 0.2, 5)
        cost, z = rng.uniform(0.5, 2, 5), rng.uniform(0, 1, 5)
        price = 0.8 * cost + 0.5 * z + 0.4 * xi + rng.uniform(0, 0.5, 5)
        ev = np.exp(x - 1.5 * price + xi)
        share = ev / (1 + ev.sum())
        rows += [
            (m, j, share[j], price[j], x[j], cost[j], z[j], cost[j] * z[j])
            for j in range(5)
        ]
    return pd.DataFrame(
        rows, columns=["m", "p", "share", "price", "x1", "cost", "z", "cz"]
    )


def _blp(data, **kw):
    return sp.blp(
        data,
        shares="share",
        prices="price",
        x_linear=["x1"],
        instruments=["cost", "z", "cz"],
        market_id="m",
        product_id="p",
        n_draws=40,
        seed=0,
        **kw,
    )


@pytest.mark.parametrize("c", FACTORS)
@pytest.mark.parametrize("column", ["x1", "price"])
def test_blp_units(market, column, c):
    """The case that failed: the share inversion did not converge for ``x1``."""
    kw = dict(x_random=[column], n_starts=3)
    base = _blp(market, **kw)
    moved = _blp(market.assign(**{column: market[column] * c}), **kw)
    back = np.array([c if n == column else 1.0 for n in base.linear_params.index])
    # tol_outer = 1e-6 on the scaled gradient bounds the search
    np.testing.assert_allclose(
        moved.linear_params * back, base.linear_params, rtol=1e-5
    )
    np.testing.assert_allclose(moved.se_linear * back, base.se_linear, rtol=1e-5)
    np.testing.assert_allclose(
        moved.nonlinear_params * c, base.nonlinear_params, rtol=1e-4, atol=1e-6
    )
    np.testing.assert_allclose(moved.own_elasticities, base.own_elasticities, rtol=1e-5)


def test_blp_start_value_is_in_the_units_of_the_data(market):
    c = 2.0**10
    base = _blp(market, x_random=["x1"], n_starts=1, sigma0=[0.8])
    moved = _blp(
        market.assign(x1=market["x1"] * c),
        x_random=["x1"],
        n_starts=1,
        sigma0=[0.8 / c],
    )
    assert base.model_info["sigma0"] == [0.8]
    assert moved.model_info["sigma0"] == [0.8 / c]
    np.testing.assert_allclose(
        moved.linear_params * [1, c, 1], base.linear_params, rtol=1e-5
    )


@pytest.mark.parametrize("c", FACTORS)
@pytest.mark.parametrize("trait", ["exposure", "outcome"])
def test_mr_cml_trait_units(trait, c):
    rng = np.random.default_rng(0)
    bx, sx = rng.uniform(0.05, 0.2, 30), 0.01 * rng.uniform(0.8, 1.2, 30)
    sy = 0.015 * rng.uniform(0.8, 1.2, 30)
    bx_hat = bx + sx * rng.normal(size=30)
    by_hat = 0.3 * bx + sy * rng.normal(size=30)
    cx, cy = (c, 1.0) if trait == "exposure" else (1.0, c)
    base = sp.mr_cml(bx_hat, by_hat, sx, sy, n=10000)
    moved = sp.mr_cml(bx_hat * cx, by_hat * cy, sx * cx, sy * cy, n=10000)
    # tol = 1e-7 on the causal effect, within a factor 16 of its size
    assert moved.estimate * cx / cy == pytest.approx(base.estimate, rel=1e-5)
    assert moved.se * cx / cy == pytest.approx(base.se, rel=1e-5)
    assert moved.K_selected == base.K_selected
    assert moved.p_value == pytest.approx(base.p_value, rel=1e-3)
