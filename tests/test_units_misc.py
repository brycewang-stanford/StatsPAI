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


@pytest.mark.parametrize("c", FACTORS)
def test_hurdle_near_poisson_counts(c):
    """Little overdispersion: the search for ln_alpha used to run off to
    minus infinity with a covariate in small units, at a lower likelihood."""
    rng = np.random.default_rng(1)
    age = rng.normal(size=300)
    rate = np.exp(0.3 + 0.45 * age) * rng.gamma(5.0, 0.2, 300)
    visits = rng.poisson(rate) * (rng.random(300) < 0.8)
    data = pd.DataFrame({"visits": visits, "age": age})
    spec = dict(y="visits", x=["age"], count_model="negbin")
    base = sp.hurdle(data=data, **spec)
    moved = sp.hurdle(data=data.assign(age=age * c), **spec)
    back = np.array([c if "age" in n else 1.0 for n in base.params.index])
    assert np.isfinite(base.std_errors).all()
    # the Newton steps at the end converge quadratically
    np.testing.assert_allclose(moved.params * back, base.params, rtol=1e-7)
    np.testing.assert_allclose(moved.std_errors * back, base.std_errors, rtol=1e-6)


def _rjive_data():
    rng = np.random.default_rng(3)
    z, w, u = rng.normal(size=(200, 12)), rng.normal(size=200), rng.normal(size=200)
    d = z[:, 0] + 0.5 * z[:, 1] + 0.4 * w + 0.6 * u + rng.normal(size=200)
    return 1.5 * d + 0.3 * w + u, d, z, w


@pytest.mark.parametrize("c", (*FACTORS, 1000.0))
def test_rjive_instrument_units_and_location(c):
    y, d, z, w = _rjive_data()
    base = sp.iv.rjive(y, d, z, w, ridge=5.0)
    moved = z.copy()
    moved[:, 0] = c * z[:, 0] + c
    other = sp.iv.rjive(y, d, moved, w * c, ridge=5.0)
    assert other.params["endog0"] == pytest.approx(base.params["endog0"], rel=1e-9)
    assert other.std_errors["endog0"] == pytest.approx(
        base.std_errors["endog0"], rel=1e-9
    )


def test_rjive_matches_the_formula_with_unpenalised_controls():
    """Leave-one-out fit of a ridge regression computed by deleting each row
    of the normal equations would refit the scales; with the scales held, the
    textbook identity ``(fit - h d) / (1 - h)`` is the deleted fit."""
    y, d, z, w = _rjive_data()
    n, ridge = len(y), 5.0
    W = np.column_stack([np.ones(n), w])
    net = z - W @ np.linalg.lstsq(W, z, rcond=None)[0]
    net = net / np.sqrt(np.mean(net**2, axis=0))
    X = np.column_stack([W, net])
    penalty = np.diag([0.0, 0.0] + [ridge] * net.shape[1])
    deleted = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        gram = X[keep].T @ X[keep] + penalty
        deleted[i] = X[i] @ np.linalg.solve(gram, X[keep].T @ d[keep])
    instrument = np.column_stack([deleted, W])
    beta = np.linalg.solve(instrument.T @ np.column_stack([d, W]), instrument.T @ y)
    fit = sp.iv.rjive(y, d, z, w, ridge=ridge)
    assert fit.params["endog0"] == pytest.approx(beta[0], rel=1e-9)


def test_rdit_bandwidth_of_dates_day_numbers_and_years():
    """The same daily series with time as dates, day numbers and years."""
    rng = np.random.default_rng(4)
    day = np.arange(400.0)
    y = 2.0 * np.sin(day / 90.0) + (day >= 200) + rng.normal(size=400)
    dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(day, unit="D")
    data = pd.DataFrame({"y": y, "date": dates, "day": day, "year": day / 365.25})
    by_date = sp.rdit(data, y="y", time="date", cutoff="2020-07-19")
    by_day = sp.rdit(data, y="y", time="day", cutoff=200)
    by_year = sp.rdit(data, y="y", time="year", cutoff=200 / 365.25)
    for other, unit in ((by_day, 1.0), (by_year, 365.25)):
        assert other.model_info["bandwidth"] * unit == pytest.approx(
            by_date.model_info["bandwidth"], rel=1e-9
        )
        assert other.estimate == pytest.approx(by_date.estimate, rel=1e-8)
        assert other.se == pytest.approx(by_date.se, rel=1e-8)


@pytest.mark.parametrize("c", FACTORS)
@pytest.mark.parametrize("family", ["netlm", "netlogit"])
def test_network_regression_units(family, c):
    rng = np.random.default_rng(5)
    x1, x2 = rng.normal(size=(2, 15, 15))
    latent = 0.5 * x1 - 0.3 * x2 + rng.logistic(size=(15, 15))
    y = latent if family == "netlm" else (latent > 0).astype(float)
    fit = getattr(sp, family)
    spec = dict(directed=True, nperm=20, seed=0)
    base = fit(y, {"x1": x1, "x2": x2}, **spec).coefficients
    moved = fit(y, {"x1": c * x1, "x2": x2}, **spec).coefficients
    back = np.array([1.0, c, 1.0])
    for column in ("coef", "se"):
        np.testing.assert_allclose(moved[column] * back, base[column], rtol=1e-9)
    np.testing.assert_array_equal(moved["p_qap"], base["p_qap"])
    if family == "netlm":
        scaled = fit(c * y, {"x1": x1, "x2": x2}, **spec).coefficients
        np.testing.assert_allclose(scaled["coef"], c * base["coef"], rtol=1e-9)
        np.testing.assert_array_equal(scaled["p_qap"], base["p_qap"])


@pytest.mark.parametrize("c", FACTORS)
def test_dyadic_regression_units(c):
    rng = np.random.default_rng(6)
    i, j = np.triu_indices(12, 1)
    data = pd.DataFrame({"i": i, "j": j, "x": rng.normal(size=i.size)})
    data["y"] = 1.0 + 0.5 * data["x"] + rng.normal(size=i.size)
    base = sp.dyadic_regression(
        data, y="y", covariates=["x"], i="i", j="j"
    ).coefficients
    moved = sp.dyadic_regression(
        data.assign(x=data["x"] * c), y="y", covariates=["x"], i="i", j="j"
    ).coefficients
    numbers = [k for k in ("coef", "se") if k in base]
    assert numbers
    for column in numbers:
        np.testing.assert_allclose(moved[column] * [1, c], base[column], rtol=1e-9)


@pytest.mark.parametrize("name", ["random_forest", "boosting"])
def test_tree_ensembles_grow_the_same_trees_in_any_unit(name):
    """scikit-learn stops at nodes of impurity below 2.2e-16: an outcome times
    2^-30 gave stumps."""
    d = sp.cps_wage().head(300)
    call = dict(formula="log_wage ~ education + experience", n_trees=20, seed=0)
    fit = getattr(sp, name)(d, **call)
    small = getattr(sp, name)(d.assign(log_wage=d["log_wage"] * 2.0**-30), **call)
    np.testing.assert_allclose(
        small.predict(d) * 2.0**30, fit.predict(d), rtol=1e-12, atol=0
    )
    column = "impurity" if name == "random_forest" else "gain"
    np.testing.assert_allclose(
        small.importance[column] * 2.0**60, fit.importance[column], rtol=1e-12, atol=0
    )
