"""Iterated 3SLS, ``sp.three_sls(method="iterative")``, against Stata and R.

References: Stata 18 MP ``reg3 ..., ireg3`` and R systemfit 1.1-30
``systemfit("3SLS", maxit = )``, both with tight stopping rules, on the same
CSV (``_fixtures/_generate_i3sls_*``): three equations, missing values, ties,
errors of different scale.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
D = pd.read_csv(FIX / "i3sls_data.csv")
STATA = pd.read_csv(FIX / "i3sls_Stata.csv", skipinitialspace=True)
R = json.loads((FIX / "i3sls_R.json").read_text(encoding="utf-8"))
Z = ["x1", "x2", "w1", "w2", "w3"]
EQ = {
    "a": ("y1", ["x1", "x2"], ["y2"]),
    "b": ("y2", ["x2", "w1"], ["y1", "y3"]),
    "c": ("y3", ["x1", "w2", "w3"], ["y1"]),
}
# the order of e(b): each equation as written, the constant last
ORDER = [
    *("a:y2", "a:x1", "a:x2", "a:Intercept"),
    *("b:y1", "b:y3", "b:x2", "b:w1", "b:Intercept"),
    *("c:y1", "c:x1", "c:w2", "c:w3", "c:Intercept"),
]
OPTIONS = {
    "plain": {},
    "dfk": {"dfk": True},
    "con": {"constraints": ["[a]x2 + [b]x2 = 0"]},
}


def fit(data=D, maxiter=1000, tol=1e-13, **kw):
    return sp.three_sls(
        EQ, data, instruments=Z, method="iterative", maxiter=maxiter, tol=tol, **kw
    )


def _stata(key):
    part = STATA[STATA["key"] == key]
    return part["b"].to_numpy(float), part["se"].to_numpy(float)


def _r(key):
    ref = R[key]
    names = [
        t.replace("_", ":").replace("(Intercept)", "Intercept") for t in ref["term"]
    ]
    return pd.DataFrame({"b": ref["b"], "se": ref["se"]}, index=names).loc[ORDER]


@pytest.mark.parametrize("key", list(OPTIONS))
def test_converged_estimates(key):
    out = fit(**OPTIONS[key])
    assert out.method == "I3SLS" and out.n_obs == 155
    assert out.model_info["converged"]
    b, se = out.params[ORDER], out.std_errors[ORDER]
    ref = _r(key)
    np.testing.assert_allclose(b, ref["b"], rtol=1e-9)
    np.testing.assert_allclose(se, ref["se"], rtol=1e-9)
    want_b, want_se = _stata(key)
    np.testing.assert_allclose(b, want_b, rtol=1e-9)
    np.testing.assert_allclose(se, want_se, rtol=1e-9)


def test_small_changes_the_reference_distribution_only():
    out, plain = fit(small=True), fit()
    b, se = _stata("small")
    np.testing.assert_allclose(out.params[ORDER], b, rtol=1e-9)
    np.testing.assert_allclose(out.std_errors[ORDER], se, rtol=1e-9)
    assert out.df_resid == 3 * 155 - 14 and np.all(out.pvalues > plain.pvalues)


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_the_first_iterations(steps):
    """``maxiter`` counts what ``iterate()`` and ``maxit`` count."""
    with pytest.warns(sp.exceptions.ConvergenceWarning, match="three_sls"):
        out = fit(maxiter=steps, tol=0)
    assert out.model_info["n_iter"] == steps and not out.model_info["converged"]
    ref = _r(f"iter{steps}")
    np.testing.assert_allclose(out.params[ORDER], ref["b"], rtol=1e-9)
    np.testing.assert_allclose(out.std_errors[ORDER], ref["se"], rtol=1e-9)
    b, se = _stata(f"iter{steps}")
    np.testing.assert_allclose(out.params[ORDER], b, rtol=1e-9)
    np.testing.assert_allclose(out.std_errors[ORDER], se, rtol=1e-9)


def test_default_stopping_rule_and_the_two_step_estimate():
    out = sp.three_sls(EQ, D, instruments=Z, method="iterative")
    b, se = _stata("plain")
    np.testing.assert_allclose(out.params[ORDER], b, rtol=1e-6)
    np.testing.assert_allclose(out.std_errors[ORDER], se, rtol=1e-6)
    two = sp.three_sls(EQ, D, instruments=Z)
    b, se = _stata("twostep")
    np.testing.assert_allclose(two.params[ORDER], b, rtol=1e-9)
    np.testing.assert_allclose(two.std_errors[ORDER], se, rtol=1e-9)
    assert "n_iter" not in two.model_info


def test_the_stata_command_line():
    eqs = "(a: y1 y2 x1 x2) (b: y2 y1 y3 x2 w1) (c: y3 y1 x1 w2 w3)"
    out = sp.stata(f"reg3 {eqs}, exog({' '.join(Z)}) ireg3", data=D)
    b, se = _stata("plain")
    np.testing.assert_allclose(out.params[ORDER], b, rtol=1e-6)
    np.testing.assert_allclose(out.std_errors[ORDER], se, rtol=1e-6)


@pytest.mark.parametrize(
    "option, key",
    [("iterate(0)", "iter0"), ("iterate(1)", "iter1"), ("iter(3)", "iter3")],
)
def test_the_stata_command_line_with_a_number_of_steps(option, key):
    """``iterate(0)`` was dropped: the converged estimate without a note.
    Stata takes one step, as with ``iterate(1)``."""
    eqs = "(a: y1 y2 x1 x2) (b: y2 y1 y3 x2 w1) (c: y3 y1 x1 w2 w3)"
    line = f"reg3 {eqs}, exog({' '.join(Z)}) ireg3 {option}"
    assert not sp.from_stata(line)["notes"]
    with pytest.warns(sp.exceptions.ConvergenceWarning):
        out = sp.stata(line, data=D)
    b, se = _stata(key)
    np.testing.assert_allclose(out.params[ORDER], b, rtol=1e-9)
    np.testing.assert_allclose(out.std_errors[ORDER], se, rtol=1e-9)


def test_units_row_order_index_and_a_dependent_column():
    base = fit(tol=1e-11)
    moved = D.sample(frac=1, random_state=3)
    moved.index = [f"r{i}" for i in range(len(moved))]
    np.testing.assert_allclose(fit(moved, tol=1e-11).params, base.params, rtol=1e-7)
    small = D.assign(y1=D["y1"] * 1e-5)
    scaled = fit(small, tol=1e-11)
    assert scaled.params["a:x1"] == pytest.approx(base.params["a:x1"] * 1e-5, rel=1e-7)
    assert scaled.params["b:y1"] == pytest.approx(base.params["b:y1"] * 1e5, rel=1e-7)
    extra = D.assign(copy=2 * D["x1"] - D["x2"])
    eq = {**EQ, "a": ("y1", ["x1", "x2", "copy"], ["y2"])}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = sp.three_sls(eq, extra, instruments=Z, method="iterative", tol=1e-11)
    assert any("copy" in str(w.message) for w in caught)
    np.testing.assert_allclose(out.params[ORDER], base.params[ORDER], rtol=1e-6)


def test_equations_that_become_one_are_refused():
    """With ``x1`` in the second equation it contains every variable of the
    first. The residual correlation goes to one, the coefficient of ``y3`` to
    zero and that of ``y1`` to the inverse of the first equation's: Stata and
    R print this as two equations."""
    eq = {**EQ, "b": ("y2", ["x1", "x2", "w1"], ["y1", "y3"])}
    with pytest.raises(sp.exceptions.IdentificationFailure, match="'a' and 'b'"):
        sp.three_sls(eq, D, instruments=Z, method="iterative", maxiter=1000)
    assert sp.three_sls(eq, D, instruments=Z).method == "3SLS"


def _weak_system(seed):
    """Instruments ten times weaker than the errors."""
    rng = np.random.default_rng(seed)
    x, u = rng.normal(size=(120, 5)), rng.normal(size=(120, 3))
    e = u @ np.array([[1, 0.6, -0.7], [0, 0.8, 0.3], [0, 0, 0.5]])
    index = [x[:, 0] + 0.5 * x[:, 1], x[:, 2] - x[:, 1], x[:, 3] - 0.8 * x[:, 4]]
    system = np.array([[1, -0.4, 0], [0.4, 1, 0.4], [-0.3, 0, 1]])
    y = np.linalg.solve(system, (0.1 * np.column_stack(index) + e).T).T
    return pd.DataFrame(np.column_stack([y, x]), columns=["y1", "y2", "y3", *Z])


def test_an_iteration_that_runs_away_is_refused():
    """It was returned with coefficients of 1e49 and a warning to raise
    ``maxiter``, which ended in a ``LinAlgError``. Whatever the outcome, it is
    now an estimate of ordinary size or a named refusal."""
    refused, returned = 0, 0
    for seed in range(40):
        data = _weak_system(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out = sp.three_sls(
                    EQ, data, instruments=Z, method="iterative", maxiter=1000
                )
            except sp.exceptions.ConvergenceFailure as exc:
                assert exc.diagnostics["equation"] in EQ
                refused += 1
            except sp.exceptions.IdentificationFailure:
                pass
            else:
                spread = data[["y1", "y2", "y3"]].std().to_numpy()
                assert np.all(np.sqrt(np.diag(out.sigma)) <= 1e3 * spread)
                returned += 1
    assert refused >= 3 and returned >= 3


@pytest.mark.parametrize("key", list(OPTIONS))
def test_a_divergent_iteration_is_refused_with_every_option(key):
    with pytest.raises(sp.exceptions.ConvergenceFailure, match="diverges"):
        fit(_weak_system(4), **OPTIONS[key])


@pytest.mark.parametrize("method", ["3sls", "2sls"])
@pytest.mark.parametrize("option", [{"maxiter": 5}, {"tol": 1e-4}])
def test_iteration_arguments_warn_without_iteration(method, option):
    with pytest.warns(sp.exceptions.StatsPAIWarning, match="have no effect"):
        out = sp.three_sls(EQ, D, instruments=Z, method=method, **option)
    plain = sp.three_sls(EQ, D, instruments=Z, method=method)
    np.testing.assert_allclose(out.params, plain.params, rtol=1e-15)


@pytest.mark.parametrize(
    "bad",
    [{"maxiter": v} for v in (0, 2.5, None, np.nan, np.inf, "5", True)]
    + [{"tol": v} for v in (-1.0, None, np.nan, np.inf, "0")],
)
def test_bad_iteration_arguments(bad):
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.three_sls(EQ, D, instruments=Z, method="iterative", **bad)
