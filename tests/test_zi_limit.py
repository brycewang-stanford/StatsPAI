"""Zero-inflated fits whose inflation part has no finite estimate.

What was reported used to depend on where the optimiser gave up on the way to
infinity: across row orders and platforms the count coefficients moved by up
to 1e-3, robust standard errors by 1e-3, and ``converged`` and the warning
flipped. The fit is now the maximum of the limit model (``_zi_limit``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

import statspai as sp
from statspai.exceptions import ConvergenceWarning
from statspai.regression import _zi_limit
from statspai.regression._optim_helpers import ml_scores_hessian

FUNCTIONS = ["zip_model", "zinb"]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, fn)(*args, **kwargs)


def _group(seed: int = 5, n: int = 500) -> pd.DataFrame:
    """``s = 1`` has sampling zeros, fewer than the count part expects."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    s = (rng.uniform(size=n) < 0.3).astype(float)
    structural = (rng.uniform(size=n) < 1 / (1 + np.exp(0.5 - 0.7 * x))) & (s == 0)
    frailty = rng.gamma(2.0, 0.5, n)
    y = np.where(structural, 0, rng.poisson(np.exp(0.6 + 0.4 * x + 0.5 * s) * frailty))
    y[np.flatnonzero((s == 1) & (y == 0))[2:]] = 1
    return pd.DataFrame({"y": y, "x": x, "s": s, "g": 1 - s})


def _split(seed: int = 9, n: int = 300) -> pd.DataFrame:
    """``w`` tells zeros from positive counts without error."""
    rng = np.random.default_rng(seed)
    x, w = rng.normal(size=n), rng.normal(size=n)
    y = np.where(w > 0.7, 0, 1 + rng.poisson(np.exp(0.6 + 0.4 * x)))
    return pd.DataFrame({"y": y, "x": x, "w": w})


@pytest.mark.parametrize("fn", FUNCTIONS)
@pytest.mark.parametrize("inflate", [["x", "s"], ["x", "g"]])
def test_row_order_does_not_matter(fn, inflate):
    d = _group()
    fits = [
        _quiet(fn, data=e, y="y", x=["x", "s"], inflate=inflate, robust="robust")
        for e in (d, d.iloc[::-1], d.sample(frac=1, random_state=3))
    ]
    first = fits[0]
    assert first.model_info["separation"] == "quasi-complete"
    for other in fits[1:]:
        # every coefficient, the separated ones included
        np.testing.assert_allclose(other.params, first.params, rtol=1e-8)
        np.testing.assert_allclose(other.std_errors, first.std_errors, rtol=1e-8)
        assert other.model_info["separated_terms"] == (
            first.model_info["separated_terms"]
        )
        assert other.model_info["converged"] and first.model_info["converged"]


@pytest.mark.parametrize("nb", [False, True])
def test_stopping_point_does_not_matter(nb):
    """The limit reached from different places on the way to it is the same."""
    d = _group()
    ones = np.ones(len(d))
    X = np.column_stack([ones, d.x, d.s])
    fit = _quiet("zinb" if nb else "zip_model", data=d, y="y", x=["x", "s"])
    limits = []
    for far, jitter in ((-7.0, 0.0), (-12.0, 0.01), (-25.0, -0.01), (-60.0, 0.02)):
        theta = fit.params.to_numpy(dtype=float).copy()
        theta[5] = far
        theta[:5] += jitter
        limit, _ = _zi_limit.limit_fit(
            d.y.to_numpy(), X, X, theta, nb=nb, robust="robust"
        )
        limits.append(limit)
    for limit in limits:
        np.testing.assert_allclose(limit.theta, fit.params, rtol=1e-8)
        np.testing.assert_allclose(limit.se, limits[0].se, rtol=1e-8)


def test_reported_likelihood_is_the_supremum():
    """No finite value of the separated coefficient does better, and the
    likelihood approaches the reported one from below."""
    d = _group()
    X = np.column_stack([np.ones(len(d)), d.x, d.s])
    fit = _quiet("zip_model", data=d, y="y", x=["x", "s"])
    theta = fit.params.to_numpy(dtype=float).copy()
    path = []
    for value in (-2.0, -5.0, -10.0, -15.0):
        theta[5] = value
        path.append(_zi_limit._loglik(d.y.to_numpy(float), X, X, False, theta))
    gaps = fit.model_info["ll"] - np.array(path)
    assert np.all(gaps > 0) and np.all(np.diff(gaps) < 0)
    assert gaps[-1] < 1e-4


@pytest.mark.parametrize("vce", ["nonrobust", "robust"])
def test_without_excess_zeros_it_is_the_poisson_regression(vce):
    rng = np.random.default_rng(6)
    x = rng.normal(size=600)
    y = rng.poisson(np.exp(0.8 + 0.4 * x))
    y[np.flatnonzero(y == 0)[::2]] = 1
    d = pd.DataFrame({"y": y, "x": x})
    with pytest.warns(ConvergenceWarning, match="no structural zeros are expected"):
        fit = sp.zip_model(data=d, y="y", x=["x"], robust=vce)
    pois = sp.poisson("y ~ x", data=d, robust=vce)
    assert fit.model_info["separation"] == "complete"
    for term in ("Intercept", "x"):
        assert fit.params[term] == pytest.approx(pois.params[term], rel=1e-9)
        assert fit.std_errors[term] == pytest.approx(pois.std_errors[term], rel=1e-7)
    assert fit.model_info["ll"] == pytest.approx(pois.model_info["ll"], rel=1e-11)


def test_complete_separation_leaves_the_regression_on_the_other_rows():
    d = _split()
    fit = _quiet("zip_model", data=d, y="y", x=["x"], inflate=["w"])
    rest = sp.poisson("y ~ x", data=d[d.w <= 0.7])
    for term in ("Intercept", "x"):
        assert fit.params[term] == pytest.approx(rest.params[term], rel=1e-9)
        assert fit.std_errors[term] == pytest.approx(rest.std_errors[term], rel=1e-7)
    assert fit.model_info["ll"] == pytest.approx(rest.model_info["ll"], rel=1e-11)
    pi = fit.predict(what="inflate")
    np.testing.assert_allclose(pi, (d.w > 0.7).astype(float), atol=1e-12)


@pytest.mark.parametrize("fn", FUNCTIONS)
def test_units_of_the_separating_regressor(fn):
    """With ``w`` in thousands the search used to end on a flat stretch: no
    structural zeros at all, far below the maximum."""
    d = _split()
    a = _quiet(fn, data=d, y="y", x=["x"], inflate=["w"])
    b = _quiet(fn, data=d.assign(w=1000 * d.w), y="y", x=["x"], inflate=["w"])
    assert b.model_info["ll"] == pytest.approx(a.model_info["ll"], rel=1e-10)
    shared = ["Intercept", "x"]
    np.testing.assert_allclose(b.params[shared], a.params[shared], rtol=1e-8)
    np.testing.assert_allclose(b.std_errors[shared], a.std_errors[shared], rtol=1e-8)


def test_flat_stretch_beside_a_higher_maximum():
    """The search used to leap onto a flat stretch and stop at a log
    likelihood of -722.675. The reference value is the best of Newton climbs
    from 60 random starts (59 of them end there), made once offline."""
    rng = np.random.default_rng(39)
    n = 400
    x = rng.normal(size=n)
    w = 1000.0 * (rng.normal(size=n) + 3)
    g = (rng.random(n) < 0.2).astype(float)
    zero = rng.random(n) < 1 / (1 + np.exp(0.8 - 0.8 * x))
    y = np.where(zero & (g == 0), 0, rng.poisson(np.exp(0.9 + 0.4 * x)))
    y = np.where((g == 1) & (y == 0), 1, y)
    d = pd.DataFrame({"y": y, "x": x, "g": g, "w": w})
    fit = _quiet("zinb", data=d, y="y", x=["x", "g"], inflate=["x", "g", "w"])
    assert fit.model_info["ll"] == pytest.approx(-660.188383, abs=2e-6)
    assert fit.model_info["separated_terms"] == ["inflate:g"]


@pytest.mark.parametrize("fn", FUNCTIONS)
def test_category_with_zero_counts_only(fn):
    """Its count coefficient runs to minus infinity; the other estimates are
    those of the fit without the category."""
    d = _group()
    d["none"] = 0.0
    d.loc[d.index[:40], "none"] = 1.0
    d.loc[d.none == 1, "y"] = 0
    a = _quiet(fn, data=d, y="y", x=["x", "none"], inflate=["x"])
    b = _quiet(fn, data=d[d.none == 0], y="y", x=["x"], inflate=["x"])
    assert a.model_info["separated_terms"] == ["none"]
    shared = [t for t in b.params.index]
    np.testing.assert_allclose(a.params[shared], b.params[shared], rtol=1e-6)
    np.testing.assert_allclose(a.std_errors[shared], b.std_errors[shared], rtol=1e-6)
    assert a.model_info["ll"] == pytest.approx(b.model_info["ll"], rel=1e-10)
    assert np.all(a.predict(what="mean")[d.none == 1] < 1e-12)


def test_predictions_ignore_the_placeholder_variance():
    """The separated coefficients carry standard errors of order 1e6. A
    prediction does not depend on them, and neither does its standard error,
    whichever category is the reference."""
    d = _group()
    a = _quiet("zip_model", data=d, y="y", x=["x", "s"], inflate=["x", "s"])
    b = _quiet("zip_model", data=d, y="y", x=["x", "s"], inflate=["x", "g"])
    assert max(a.std_errors) > 1e5 and max(b.std_errors) > 1e5
    for what in ("mean", "inflate", "pr0"):
        pa = a.predict(what="confidence", of=what)
        pb = b.predict(what="confidence", of=what)
        np.testing.assert_allclose(pa["yhat"], pb["yhat"], atol=1e-10)
        np.testing.assert_allclose(pa["se"], pb["se"], atol=1e-8)


def test_hc1_counts_every_coefficient_of_the_model():
    d = _group()
    kw = dict(data=d, y="y", x=["x", "s"])
    hc1 = _quiet("zip_model", robust="hc1", **kw).std_errors
    stata = _quiet("zip_model", robust="robust", **kw).std_errors
    n = len(d)
    ratio = np.sqrt((n / (n - 6)) / (n / (n - 1)))
    keep = [t for t in hc1.index if t != "inflate:s"]
    np.testing.assert_allclose(hc1[keep] / stata[keep], ratio, rtol=1e-10)


@pytest.mark.parametrize("fn", FUNCTIONS)
def test_ordinary_fit_is_not_a_limit(fn):
    rng = np.random.default_rng(1)
    n = 800
    x, g = rng.normal(size=n), (rng.random(n) < 0.1).astype(float)
    zero = rng.random(n) < 1 / (1 + np.exp(1.0 - 0.5 * x - 1.5 * g))
    y = np.where(zero, 0, rng.poisson(np.exp(0.8 + 0.3 * x) * rng.gamma(2, 0.5, n)))
    d = pd.DataFrame({"y": y, "x": x, "g": g})
    fit = _quiet(fn, data=d, y="y", x=["x", "g"])
    assert fit.model_info["separation"] is None
    assert fit.model_info["separated_terms"] == []
    assert fit.std_errors.max() < 10


@pytest.mark.parametrize("ln_alpha", [None, -0.5, -4.0])
def test_closed_form_derivatives(ln_alpha):
    """Scores and Hessian against the complex step of the log likelihood."""
    rng = np.random.default_rng(0)
    n, nb = 300, ln_alpha is not None
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    Z = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = 1.0 * rng.poisson(np.exp(X @ [0.5, 0.4])) * (rng.random(n) < 0.6)
    mixed = rng.random(n) < 0.7
    certain = (y == 0) & ~mixed & (rng.random(n) < 0.3)
    eye, none = np.eye(2), np.zeros((2, 0))
    face = _zi_limit._Face(certain, mixed, eye, none, eye, none, np.zeros(2))
    model = _zi_limit._Model(y, X, Z, nb, face)
    psi = np.array([0.4, 0.3, -0.2, 0.6] + ([ln_alpha] if nb else []))

    def rows(t):
        eta, zeta = model.D[0] @ t[:2], model.D[1] @ t[2:4]
        return _zi_limit._row_loglik(model.y, eta, zeta, t[-1], nb, model.mixed)

    scores, H = model.derivatives(psi)
    scores_ref, H_ref = ml_scores_hessian(rows, psi)
    np.testing.assert_allclose(scores, scores_ref, atol=1e-12)
    np.testing.assert_allclose(H, H_ref, atol=1e-9 * np.abs(H_ref).max())


def test_largest_margin_direction():
    # the shortest u with u1 >= 1 and (u1 + u2) / 2 >= 1 is (1, 1)
    A = np.array([[1.0, 0.0], [0.5, 0.5], [3.0, 2.0]])
    np.testing.assert_allclose(_zi_limit._largest_margin(A), [1.0, 1.0], atol=1e-12)
    # no direction is positive on both of these
    assert _zi_limit._largest_margin(np.array([[1.0, 0.0], [-1.0, 0.0]])) is None


def test_largest_margin_with_rows_equal_up_to_rounding():
    """Rows that differ in the last bit only, as BLAS leaves them on some
    machines. The non-negative least squares of scipy 1.15 lost the direction in
    some of these cases, so that complete separation went unreported on
    Linux with Python 3.10."""
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = rng.integers(-5, 6, 900).astype(float)
        side = np.where(x > 0.5, 1.0, -1.0)
        A = np.column_stack([np.ones_like(x), x]) * side[:, None]
        for _ in range(50):
            noisy = A * (1.0 + 2e-16 * rng.integers(-1, 2, A.shape))
            u = _zi_limit._largest_margin(noisy)
            assert u is not None
            np.testing.assert_allclose(u, [-1.0, 2.0], rtol=1e-12)


def test_largest_margin_finds_every_separating_direction():
    """The shortest vector solves its optimality conditions, and none is found
    exactly when a non-negative combination of the rows vanishes."""
    rng = np.random.default_rng(1)
    for case in range(200):
        q = int(rng.integers(2, 7))
        rows = np.round(rng.normal(size=(int(rng.integers(30, 300)), q)) * 1.5)
        direction = rng.normal(size=q)
        index = rows @ direction
        keep = np.abs(index) > 0.05
        A = rows[keep] * np.sign(index[keep])[:, None]
        u = _zi_limit._largest_margin(A)
        assert u is not None
        slack = A @ u - 1.0
        assert slack.min() > -1e-9
        binding = A[slack < 1e-9]
        weights = nnls(binding.T, u)[0]  # u is a non-negative mix of these
        np.testing.assert_allclose(binding.T @ weights, u, atol=1e-7 * np.abs(u).max())
        if case % 2:  # a row and its opposite cannot both be on the right side
            assert _zi_limit._largest_margin(np.vstack([A, -A[:1]])) is None


@pytest.mark.parametrize("gap", [1.0, 1e-3, 1e-5, 1e-7])
def test_largest_margin_direction_for_a_narrow_gap(gap):
    """Two groups ``gap`` apart: the boundary is halfway between them."""
    w = np.array([-0.9, -0.4, 0.3, 0.3 + gap, 0.3 + 1.5 * gap])
    side = np.array([-1.0, -1.0, -1.0, 1.0, 1.0])
    u = _zi_limit._largest_margin(side[:, None] * np.column_stack([np.ones(5), w]))
    assert u[1] == pytest.approx(2.0 / gap, rel=1e-6)
    assert -u[0] / u[1] == pytest.approx(0.3 + gap / 2, rel=1e-9)


@pytest.mark.parametrize("gap", [0.5, 1e-3, 1e-5])
def test_separation_by_a_narrow_gap(gap):
    """However narrow the gap between zeros and positive counts, the count
    part is the regression on the rows below it."""
    d = _split()
    d["w"] = np.where(d.w > 0.7, 0.7 + gap, 0.0) + d.w - 0.7 * (d.w > 0.7)
    d.loc[d.w.nsmallest(1).index, "w"] = -3.0
    top = d.w[d.y > 0].idxmax()
    d.loc[top, "w"] = d.w[d.y == 0].min() - gap
    fit = _quiet("zip_model", data=d, y="y", x=["x"], inflate=["w"])
    rest = sp.poisson("y ~ x", data=d[d.y > 0])
    assert fit.model_info["separation"] == "complete"
    assert fit.model_info["ll"] == pytest.approx(rest.model_info["ll"], rel=1e-11)
    np.testing.assert_allclose(fit.params[rest.params.index], rest.params, rtol=1e-9)


@pytest.mark.parametrize("fn", FUNCTIONS)
def test_violations_name_the_separated_terms(fn):
    """The fit has converged, so ``violations()`` is where an agent reads that
    one term is a placeholder."""
    fit = _quiet(fn, data=_group(), y="y", x=["x", "s"])
    (entry,) = [v for v in fit.violations() if v["test"] == "separation"]
    assert entry["value"] == 1 and "inflate:s" in entry["message"]
    assert entry["severity"] == "warning"


@pytest.mark.parametrize("fn", FUNCTIONS)
def test_limit_beside_a_higher_finite_maximum(fn):
    """A search can run off to "no structural zeros" although a little zero
    inflation in one tail fits better. The likelihood falls along the ray it
    ran off on, so the better fit is only seen by looking beside the ray."""
    rng = np.random.default_rng(12)
    n = 600
    x, w = rng.normal(size=n), rng.normal(size=n)
    y = rng.poisson(np.exp(0.8 + 0.3 * x) * rng.gamma(3.0, 1 / 3.0, n))
    y[(w < -1.2) & (rng.random(n) < 0.25)] = 0
    y[(w > 0.0) & (y == 0) & (rng.random(n) < 0.35)] = 1
    d = pd.DataFrame({"y": y, "x": x, "w": w})
    nb = fn == "zinb"
    plain = _quiet("nbreg" if nb else "poisson", "y ~ x", data=d)
    fit = _quiet(fn, data=d, y="y", x=["x"], inflate=["w"])
    assert fit.model_info["separation"] is None
    assert fit.model_info["ll"] > plain.model_info["ll"] + 0.1

    X, Z = (np.column_stack([np.ones(n), v]) for v in (x, w))
    far = np.concatenate([plain.params.to_numpy(float)[:2], [-25.0, 0.0]])
    if nb:
        far = np.append(far, fit.params["ln_alpha"])
    end = _zi_limit._follow(d.y.to_numpy(float), X, Z, nb, far)
    assert end.fit is None
    assert end.ll == pytest.approx(fit.model_info["ll"], abs=1e-6)


def test_hc1_counts_alike_at_the_dispersion_boundary():
    """Without overdispersion ``zinb`` is ``zip``: ln(alpha) is not one of the
    coefficients N/(N - K) counts, separated or not."""
    rng = np.random.default_rng(2)
    d = _group()
    p = 1 / (1 + np.exp(0.4 - 0.4 * d.x - 0.3 * d.s))
    structural = (d.s == 0) & (rng.uniform(size=len(d)) < 0.4)
    d["y"] = np.where(structural, 0, rng.binomial(6, p))  # less spread than Poisson
    zeros = np.flatnonzero((d.s == 1) & (d.y == 0))
    d.loc[zeros[2:], "y"] = 1
    for inflate, separated in ((["x"], None), (["x", "s"], "quasi-complete")):
        kw = dict(data=d, y="y", x=["x"], inflate=inflate, robust="hc1")
        nb, po = _quiet("zinb", **kw), _quiet("zip_model", **kw)
        assert nb.model_info["dispersion_at_boundary"]
        assert nb.model_info["separation"] == separated
        keep = [t for t in po.std_errors.index if t != "inflate:s"]
        np.testing.assert_allclose(nb.std_errors[keep], po.std_errors[keep], rtol=2e-5)


@pytest.mark.parametrize("model", ["poisson", "negbin", "nb1"])
def test_hurdle_mean_of_a_vanishing_count_part(model):
    """``mu / (1 - f(0))`` goes to one as ``mu`` goes to zero; it was infinite
    once ``f(0)`` rounded to one. Reference: the series of the ratio."""
    from statspai.regression._zi_predict import truncated_mean

    mu = np.array([1e-320, 1e-300, 1e-40, 1e-17, 1e-12, 1e-6, 0.0])
    a = {"poisson": 0.0, "negbin": 0.7, "nb1": 0.7}[model]
    if model == "poisson":
        log_f0, want = -mu, 1.0 + mu / 2.0
    elif model == "negbin":
        log_f0, want = -np.log1p(a * mu) / a, 1.0 + (1.0 + a) * mu / 2.0
    else:
        c = np.log1p(a) / a
        log_f0, want = -mu * c, 1.0 / c + mu / 2.0
        want[-1] = 1.0  # no count part at all
    np.testing.assert_allclose(truncated_mean(mu, log_f0)[1:], want[1:], rtol=1e-11)


@pytest.mark.parametrize("model", ["negbin", "nb1"])
def test_hurdle_prediction_is_finite_far_out(model):
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    y = rng.negative_binomial(2, 2 / (2 + np.exp(0.4 + 0.8 * x))) * (
        rng.random(600) > 0.3
    )
    d = pd.DataFrame({"y": y, "x": x})
    fit = _quiet("hurdle", data=d, y="y", x=["x"], count_model=model)
    slope = float(fit.params["count:x"])
    far = pd.DataFrame({"x": [-60.0 / slope, -200.0 / slope, 0.0]})
    mean = fit.predict(far)
    count = mean / fit.predict(far, what="positive")
    disp = float(np.exp(fit.params.iloc[-1]))
    lowest = 1.0 if model == "negbin" else disp / np.log1p(disp)
    np.testing.assert_allclose(count[:2], lowest, rtol=1e-9)
    # the same numbers as the adapter of sp.margins, and as the fitted values
    same = fit.predict(what="confidence", of="mean")["yhat"]
    np.testing.assert_allclose(fit.predict(), same, rtol=1e-12)
    np.testing.assert_allclose(
        fit.predict(), fit.data_info["predicted_overall"], rtol=1e-12
    )
