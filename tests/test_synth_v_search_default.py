"""Which search over the predictor weights ``sp.synth`` runs, since 1.66.

The nested problem has many local minima. ``v_search="global"`` is compared
with R ``MSCMT`` in ``reference_parity/test_synth_global_v_parity.py``; here
the default is pinned to it, with the options that select the earlier search.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.synth._core import solve_synth_weights_adh

T0 = 10


def _panel(n_units=9, seed=3):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n_units, 2))
    load = rng.normal(size=(T0 + 4, 2))
    rows = []
    for i in range(n_units):
        shift = 1.2 if i == 0 else 0.0
        for t in range(T0 + 4):
            y = 10 + f[i] @ load[t] + shift + 0.3 * rng.normal()
            rows.append((i, t, y, f[i, 0] + 0.5 * shift, f[i, 1] ** 2))
    return pd.DataFrame(rows, columns=["unit", "time", "y", "x1", "x2"])


ID = dict(outcome="y", unit="unit", time="time", treated_unit=0, treatment_time=T0)
PRED = dict(
    covariates=["x1", "x2"],
    special_predictors=[("y", [2], "mean"), ("y", [8], "mean")],
)


def _fit(**kw):
    return sp.synth(_panel(), **ID, **{**PRED, "placebo": False, **kw})


def test_default_with_predictors_is_the_global_search():
    default, named = _fit(), _fit(v_search="global")
    assert default.model_info["v_search"] == "global"
    assert default.estimate == named.estimate
    pd.testing.assert_frame_equal(
        default.model_info["weights"], named.model_info["weights"]
    )


@pytest.mark.parametrize(
    "option",
    [
        dict(n_random_starts=4),
        dict(standardize_predictors=False),
        dict(perfect_fit="legacy"),
        dict(penalization=0.01),
        dict(method="penalized"),
    ],
    ids=lambda d: next(iter(d)),
)
def test_an_option_of_the_multistart_search_selects_it(option):
    assert _fit(**option).model_info["v_search"] == "multistart"


def test_n_random_starts_at_its_default_gives_the_old_numbers():
    old, named = _fit(n_random_starts=4), _fit(v_search="multistart")
    assert old.estimate == named.estimate


@pytest.mark.parametrize(
    "option", [dict(v_method="regression"), dict(custom_v=[1] * 4)]
)
def test_no_search_without_a_nested_fit(option):
    assert _fit(**option).model_info["v_search"] is None
    with pytest.raises(MethodIncompatibility, match="needs a nested fit"):
        _fit(v_search="global", **option)


def test_the_ridge_penalty_and_the_global_search_do_not_mix():
    with pytest.raises(MethodIncompatibility, match="without a ridge penalty"):
        _fit(v_search="global", penalization=0.1)


@pytest.mark.parametrize("seed", range(6))
def test_never_a_worse_fit_than_the_multistart_search(seed):
    """Both keep V within the same bound, so the global minimum is no higher."""
    rng = np.random.default_rng(seed)
    K, J = 2 + seed % 4, 6 + 2 * seed
    X, Z = rng.normal(size=(K, J + 1)), rng.normal(size=(8, J + 1))
    args = (X[:, 0], X[:, 1:], Z[:, 0], Z[:, 1:])
    best = solve_synth_weights_adh(*args, v_search="global")
    old = solve_synth_weights_adh(*args, v_search="multistart")
    assert best["loss"] <= old["loss"] * (1 + 1e-5)
    assert best["w"].sum() == pytest.approx(1.0, abs=1e-12)


def test_more_predictors_than_donors_inside_the_hull():
    """The balance conditions are linearly dependent: this used to raise
    ``ValueError: expected square matrix``. The weights are the true ones."""
    rng = np.random.default_rng(0)
    donors = rng.normal(size=(8, 5))
    truth = np.array([0.5, 0.3, 0.2, 0.0, 0.0])
    Z0 = rng.normal(size=(12, 5))
    fit = solve_synth_weights_adh(
        donors @ truth, donors, Z0 @ truth, Z0, v_search="global"
    )
    np.testing.assert_allclose(fit["w"], truth, atol=1e-10)
    assert fit["converged"]


def test_repeated_predictors_inside_the_hull():
    """Two copies of a predictor give the answer of one."""
    rng = np.random.default_rng(1)
    X0, Z0, Z1 = rng.normal(size=(2, 9)), rng.normal(size=(6, 9)), rng.normal(size=6)
    X1 = X0 @ rng.dirichlet(np.ones(9))
    once = solve_synth_weights_adh(X1, X0, Z1, Z0, v_search="global")
    twice = solve_synth_weights_adh(
        np.tile(X1, 2), np.tile(X0, (2, 1)), Z1, Z0, v_search="global"
    )
    assert once["in_predictor_hull"] and twice["in_predictor_hull"]
    np.testing.assert_allclose(twice["w"], once["w"], atol=1e-9)


def test_a_slow_search_says_so(monkeypatch):
    from statspai.synth import _nested_global

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fit = _fit()
    if fit.model_info["solver_best_start"] != "global_search":
        pytest.fail("the panel must need the search for this test to mean anything")
    monkeypatch.setattr(_nested_global, "SLOW_FROM", 3)
    with pytest.warns(UserWarning, match="4 predictor weights can take minutes"):
        _fit()
