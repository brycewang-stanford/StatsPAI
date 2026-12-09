"""Predictions from formulas with stateful transforms (``poly()``, ``ns()``,
``bs()``, ``center()`` ...) once the estimation frame is gone.

The fit records what the transforms memorised (R keeps ``attr(, "coefs")``
of ``poly()`` and the knots of ``ns()`` in the model's ``terms``), so
``predict(data=new)`` and ``sp.margins`` no longer need the frame the model
was fitted on. References: R 4.5.2 ``predict.lm`` on
``tests/reference_parity/_fixtures/b6_formula_fit_state_data.csv``
(``_generate_b6_formula_fit_state_R.R``), and the prediction made while the
frame is alive, which the recorded state must reproduce bit for bit.
"""

from __future__ import annotations

import gc
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._formula_state import (
    FIT_STATE_ATTR,
    fit_state_snapshot,
    frozen_model_desc,
)
from statspai.exceptions import MethodIncompatibility
from statspai.postestimation._design import _fitted_frame, equation_design

FIX = Path(__file__).parent / "reference_parity" / "_fixtures"
DATA = pd.read_csv(FIX / "b6_formula_fit_state_data.csv")
R = json.loads((FIX / "b6_formula_fit_state_R.json").read_text(encoding="utf-8"))
FAR = pd.DataFrame(
    {"hp": [30.0, 320.0], "wt": [2000.0, 7000.0], "origin": [1, 3], "year": [70, 82]}
)
# OLS on the same doubles: R and StatsPAI agree to rounding
RTOL = 1e-9


def _fit_on_temporary_slice(formula: str, **kwargs):
    """Fit on a slice nobody keeps (``data=d.loc[train]``), then collect it."""
    fit = sp.regress(formula, data=DATA.loc[DATA.train == 1].copy(), **kwargs)
    gc.collect()
    assert _fitted_frame(fit) is None  # the estimation frame is gone
    return fit


@pytest.mark.parametrize(
    "key, formula",
    [
        ("poly2", "mpg ~ poly(hp, 2)"),
        ("ns_poly_factor", "mpg ~ ns(hp, df=4) + poly(wt, 3) + factor(origin)"),
        ("poly_by_year", "mpg ~ poly(hp, 2) * year"),
    ],
)
def test_predict_after_frame_gone_matches_r(key, formula):
    fit = _fit_on_temporary_slice(formula)
    # patsy puts the factor's dummies first, R in formula order
    names = list(fit.params.index)
    r_order = [n for n in names if not n.startswith("C(")] + [
        n for n in names if n.startswith("C(")
    ]
    np.testing.assert_allclose(fit.params[r_order], R[key]["coef"], rtol=RTOL)
    test = DATA.loc[DATA.train == 0]
    np.testing.assert_allclose(
        np.asarray(fit.predict(data=test)), R[key]["test"], rtol=RTOL
    )
    # outside the range of the data: poly extrapolates its recurrence, ns
    # continues linearly from the boundary knots
    np.testing.assert_allclose(
        np.asarray(fit.predict(data=FAR)), R[key]["far"], rtol=RTOL
    )


def test_recorded_state_is_r_coefs():
    record = getattr(_fit_on_temporary_slice("mpg ~ poly(hp, 2)"), FIT_STATE_ATTR)
    ((_, poly),) = record["transforms"]["poly(hp, 2)"].values()
    np.testing.assert_allclose(poly["_alpha"], R["state"]["poly_alpha"], rtol=1e-12)
    np.testing.assert_allclose(poly["_norm2"], R["state"]["poly_norm2"], rtol=1e-12)
    record = getattr(_fit_on_temporary_slice("mpg ~ ns(hp, df=4)"), FIT_STATE_ATTR)
    ((_, ns),) = record["transforms"]["ns(hp, df=4)"].values()
    lo, hi, inner, _ = ns["_fitted"]
    assert [lo, hi] == R["state"]["ns_boundary"]
    np.testing.assert_allclose(inner, R["state"]["ns_knots"], rtol=1e-12)
    # the state, not a copy of the estimation rows
    assert "_x_fit" not in poly and "_x_fit" not in ns


rng = np.random.default_rng(7)
SIM = pd.DataFrame(
    {
        "x": rng.normal(size=300),
        "z": rng.uniform(0, 10, 300),
        "g": rng.integers(0, 3, 300),
    }
)
SIM["y"] = np.sin(SIM.x) + 0.1 * SIM.z**1.5 + 0.5 * SIM.g + rng.normal(size=300)
NEW = (
    SIM.sample(40, random_state=1)
    .reset_index(drop=True)
    .assign(x=lambda d: d.x * 1.3, z=lambda d: d.z + 0.5)
)

STATEFUL = [
    "y ~ poly(x, 3)",
    "y ~ ns(z, df=4) + poly(x, 2)",
    "y ~ bs(z, df=5) + center(x)",
    "y ~ cr(z, df=4) + standardize(x) - 1",
    "y ~ te(cr(x, df=3), cc(z, df=4)) - 1",
    "y ~ poly(x, 2):z + C(g)",
    "y ~ poly(x, 2, raw=True) + scale(z)",
    "y ~ poly(x, 2) * C(g)",
]


@pytest.mark.parametrize("formula", STATEFUL)
def test_recorded_state_reproduces_kept_frame_bit_for_bit(formula):
    rows = SIM.sample(200, random_state=0)
    fit = sp.regress(formula, data=rows)
    kept = np.asarray(fit.predict(data=NEW))
    kept_one = np.asarray(fit.predict(data=NEW.iloc[[3]]))
    del rows
    gc.collect()
    assert _fitted_frame(fit) is None
    np.testing.assert_array_equal(np.asarray(fit.predict(data=NEW)), kept)
    # one row: nothing is memorised on the new data
    np.testing.assert_array_equal(np.asarray(fit.predict(data=NEW.iloc[[3]])), kept_one)
    # the record survives pickling (MCP result store, isolated fits)
    again = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(np.asarray(again.predict(data=NEW)), kept)


@pytest.mark.parametrize(
    "fit_with",
    [
        lambda d: sp.glm("y ~ poly(x, 2) + ns(z, df=3)", data=d),
        lambda d: sp.qreg("y ~ poly(x, 2)", data=d),
        lambda d: sp.ivreg("y ~ poly(z, 2) + (x ~ g)", data=d),
    ],
    ids=["glm", "qreg", "ivreg"],
)
def test_other_estimators_record_the_state(fit_with):
    rows = SIM.sample(200, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_with(rows)
    kept = np.asarray(fit.predict(data=NEW), dtype=float)
    del rows
    gc.collect()
    np.testing.assert_array_equal(np.asarray(fit.predict(data=NEW), dtype=float), kept)


def test_margins_after_frame_gone_equal_kept():
    rows = SIM.sample(200, random_state=0)
    fit = sp.regress("y ~ poly(x, 3) + z", data=rows)
    kept = sp.margins(fit, data=NEW, variables=["x"])
    del rows
    gc.collect()
    gone = sp.margins(fit, data=NEW, variables=["x"])
    pd.testing.assert_frame_equal(gone, kept, check_exact=True)


@pytest.mark.parametrize("option", ["weights", "cluster"])
@pytest.mark.parametrize(
    "formula", ["y ~ poly(x, 2)", "y ~ center(x) + z", "y ~ ns(x, df=3)"]
)
def test_rows_dropped_before_the_design_use_the_fit_sample(option, formula):
    """⚠️ correctness: rows dropped for a missing weight or cluster value
    before the design is built are not in the memorised basis; predictions
    used to rebuild it on the whole frame. Truth: the same fit on the frame
    without those rows."""
    d = SIM.assign(w=rng.uniform(0.5, 2.0, len(SIM)), c=SIM.index % 25 * 1.0)
    col = "w" if option == "weights" else "c"
    d.loc[d.index[:40], col] = np.nan
    kwargs = {option: col}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        truth = sp.regress(formula, data=d.loc[d[col].notna()].copy(), **kwargs)
        fit = sp.regress(formula, data=d, **kwargs)
    want = np.asarray(truth.predict(data=NEW))
    np.testing.assert_allclose(np.asarray(fit.predict(data=NEW)), want, rtol=1e-10)
    del d
    gc.collect()
    np.testing.assert_allclose(np.asarray(fit.predict(data=NEW)), want, rtol=1e-10)


def test_without_a_record_new_rows_are_still_refused():
    fit = _fit_on_temporary_slice("mpg ~ poly(hp, 2)")
    delattr(fit, FIT_STATE_ATTR)
    with pytest.raises(MethodIncompatibility, match="poly") as info:
        fit.predict(data=DATA.loc[DATA.train == 0])
    assert "no longer reachable" in str(info.value.__cause__ or info.value)


def test_frozen_formula_refuses_a_transform_it_has_no_state_for():
    import patsy

    from statspai.core.utils import formula_eval_env

    desc = frozen_model_desc("center(x) + poly(z, 2)", {})
    with pytest.raises(MethodIncompatibility, match="not the ones recorded"):
        patsy.dmatrix(desc, SIM, eval_env=formula_eval_env())


def test_snapshot_of_a_design_without_stateful_transforms_is_none():
    import patsy

    di = patsy.dmatrix("x + C(g)", SIM).design_info
    assert fit_state_snapshot(di) is None


def test_equation_design_keeps_the_fit_centre_on_counterfactual_rows():
    """``sp.margins(at=...)`` after a likelihood fit evaluates the design on
    rows where a variable is set to one value; ``center(x)`` must centre on
    the estimation mean, not on that value."""
    d = SIM.assign(ys=np.maximum(SIM.y - 1.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.tobit("ys ~ center(x) + z", data=d, ll=0)
    terms = ["Intercept", "center(x)", "z"]
    at = d.assign(x=2.0)
    X = equation_design(fit, "ys ~ center(x) + z", terms, at).build(at)
    np.testing.assert_allclose(X[:, 1], 2.0 - d.x.mean(), rtol=1e-12)
    np.testing.assert_allclose(X[:, 2], d.z.to_numpy(), rtol=0)
