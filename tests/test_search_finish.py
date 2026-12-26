"""The two bandwidth / weight searches end where their criterion says.

``npregress``: around the minimum the criterion changes by less than its
rounding error while a bandwidth moves in the sixth digit, so the end point
depended on the scipy release. ``synth``: with predictor weights 1e-16 apart
the inner weights are lost to rounding, and a start could report a fit that no
predictor weights give.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

import statspai as sp
from statspai.nonparametric import _np_search
from statspai.synth import _core, _nested_global


def test_newton_finish_solves_the_first_order_condition():
    centre = np.array([0.3, -1.2])
    A = np.array([[2.0, 0.4], [0.4, 1e-6]])

    def obj(t):
        d = t - centre
        return float(1.0 + d @ A @ d + d[1] ** 4), 2 * A @ d + np.array(
            [0.0, 4 * d[1] ** 3]
        )

    lo, hi = np.full(2, -5.0), np.full(2, 5.0)
    # A is indefinite: nothing to do
    t0 = centre + np.array([1e-5, 1e-4])
    assert _np_search._newton_finish(obj, t0, obj(t0)[0], lo, hi)[0] is t0
    A[1, 1] = 0.1
    t, v = _np_search._newton_finish(obj, t0, obj(t0)[0], lo, hi)
    np.testing.assert_allclose(t, centre, atol=1e-10)
    assert v == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("ftol", [1e-14, 1e-9])
def test_npregress_does_not_depend_on_where_the_search_stops(monkeypatch, ftol):
    """A looser stopping rule of L-BFGS-B leaves the bandwidths alone."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 250))
    d = pd.DataFrame({"a": a, "b": b, "y": np.sin(a) + 0.2 * b + rng.normal(size=250)})
    want = sp.npregress(d, "y", ["a", "b"], vce="none").bandwidths
    real = _np_search.minimize

    def early(*args, **kwargs):
        if kwargs.get("method") == "L-BFGS-B":
            kwargs["options"] = {**kwargs["options"], "ftol": ftol, "gtol": 1e-6}
        return real(*args, **kwargs)

    monkeypatch.setattr(_np_search, "minimize", early)
    got = sp.npregress(d, "y", ["a", "b"], vce="none").bandwidths
    np.testing.assert_allclose(got, want, rtol=1e-7)


@pytest.mark.parametrize("seed", [0, 2, 10])
def test_every_start_of_synth_reports_the_fit_of_its_own_weights(seed):
    rng = np.random.default_rng(seed)
    K, J, T = 6, 25, 14
    F = rng.normal(size=(3, J))
    X0 = rng.normal(size=(K, 3)) @ F + rng.normal(size=(K, J))
    Z0 = rng.normal(size=(T, 3)) @ F + 0.5 * rng.normal(size=(T, J))
    X1 = X0[:, :4].mean(axis=1) + 1.5 * rng.normal(size=K)
    Z1 = Z0[:, :4].mean(axis=1) + 0.5 * rng.normal(size=T)
    fit = _core.solve_synth_weights_adh(X1, X0, Z1, Z0, random_state=0)
    A, b, _ = _core.standardize_predictors(X1, X0)
    assert len(fit["start_diagnostics"]) == 6
    for start in fit["start_diagnostics"]:
        v = start["v"]
        assert v.min() / v.max() >= 1e-8 * (1 - 1e-12)
        # W(V) from another algorithm: least squares under w >= 0 with the
        # adding-up row weighted heavily
        root = np.sqrt(v / v.max())
        rows = np.vstack([root[:, None] * b, 1e4 * np.ones(J)])
        w = nnls(rows, np.append(root * A, 1e4), maxiter=10000)[0]
        own = float(np.sum((Z1 - Z0 @ (w / w.sum())) ** 2))
        assert start["loss"] == pytest.approx(own, rel=1e-4)


def test_the_two_searches_share_the_bound():
    assert _core._MIN_V_RATIO == _nested_global.RATIO_BOUND
