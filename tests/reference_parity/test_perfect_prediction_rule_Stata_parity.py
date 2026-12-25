"""The whole perfect-prediction rule of Stata ``logit`` / ``probit`` / ``cloglog``.

Reference: Stata 18 on 131 small designs, from
``_fixtures/_generate_perfect_prediction_rule_Stata.do``. They cover both
sides of an indicator in several codings, two and three such regressors,
factors whose reference level is perfect, interactions, a regressor of four
values, and frequency / sampling weights with zeros. The number of
observations and the rows without a prediction are exact. ``cloglog``
stores no rules in Stata: there the predictions themselves are compared.
"""

from __future__ import annotations

import pathlib
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "perfect_prediction_rule.csv")
RHS = pd.read_csv(FIX / "perfect_prediction_rule_specs.csv").set_index("id")["rhs"]
REF = pd.read_csv(FIX / "perfect_prediction_rule_Stata.csv", sep=";", dtype=str)
REF = REF.fillna("")
MODELS = ["logit", "probit", "cloglog", "fweight", "pweight"]


def _fit(i, model, **kw):
    # sp.logit refuses i.g#i.h without main effects; C(g):C(h) spans the same
    rhs = RHS[i].split()
    if "i.g#i.h" in rhs and "i.g" not in rhs:
        rhs[rhs.index("i.g#i.h")] = "C(g):C(h)"
    frame = DATA[DATA["id"] == i].reset_index(drop=True)
    if model == "fweight":
        kw["weights"] = "w"
    elif model == "pweight":
        kw.update(weights="w", weights_as="sampling")
    fn = getattr(sp, model if model in ("probit", "cloglog") else "logit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fn("y ~ " + " + ".join(rhs), data=frame, tol=1e-14, maxiter=200, **kw)
        return frame, fit, np.asarray(fit.predict(frame), dtype=float)


def _floats(text):
    return np.array([float(v) for v in text.split()])


def _estimates(row):
    pairs = zip(_floats(row.b), _floats(row.se))
    return sorted(p for p in pairs if p[1] > 0)


@pytest.mark.parametrize("model", MODELS)
def test_sample_and_estimates_match_stata(model):
    compared = 0
    for row in REF[(REF["model"] == model) & (REF["rc"] == "0")].itertuples():
        i = int(row.id)
        frame, fit, p = _fit(i, model)
        inside = frame.index.isin(fit.data_info["sample_index"])
        count = {
            "fweight": frame["w"],
            "pweight": (frame["w"] > 0).astype(int),
        }.get(model, pd.Series(1, index=frame.index))
        assert int(count[inside].sum()) == int(row.N), (i, RHS[i])

        # Rows of weight zero are left out here: a cell that only they fill
        # is unidentified, which is another matter.
        counted = count.to_numpy() > 0
        without = {k for k in np.flatnonzero(np.isnan(p)) if counted[k]}
        if model == "cloglog":
            # Stata's cloglog keeps no record of the rule and predicts these
            # rows with the coefficients that are left
            assert row.missing == "" and not without
        else:
            stata = {int(k) - 1 for k in row.missing.split()}
            assert without == {k for k in stata if counted[k]}, (i, RHS[i])

        if fit.model_info["separation"]:
            continue  # no maximum left to compare
        np.testing.assert_allclose(fit.model_info["ll"], float(row.ll), rtol=1e-8)
        if "i.g#i.h" in RHS[i].split():
            continue  # the same model in another parametrisation
        if model == "cloglog":
            np.testing.assert_allclose(p, _floats(row.p), rtol=1e-6)
        np.testing.assert_allclose(
            sorted(zip(fit.params, fit.std_errors)),
            _estimates(row),
            rtol=1e-6,
            atol=1e-10,
        )
        compared += 1
    assert compared >= 80


@pytest.mark.parametrize("model", MODELS)
def test_designs_stata_refuses(model):
    """r(2000): one regressor separates the outcomes completely. A dummy is
    refused here too; a continuous regressor is fitted and flagged."""
    refused = REF[(REF["model"] == model) & (REF["rc"] == "2000")]
    assert len(refused) >= 2
    for row in refused.itertuples():
        try:
            _, fit, _ = _fit(int(row.id), model)
        except sp.exceptions.DataInsufficient:
            continue
        assert fit.model_info["separation"] == "complete"
        assert not fit.model_info["converged"]


def test_zero_side_of_a_dummy():
    """Against the numbers Stata prints (its default tolerance, so 1e-6)."""
    frame, fit, p = _fit(1, "logit")
    assert fit.model_info["perfect_prediction_omitted"] == ["d1"]
    assert fit.model_info["n_perfect_prediction_dropped"] == 4
    np.testing.assert_allclose(fit.params["x"], 0.26440664, rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors["x"], 0.81958008, rtol=1e-6)
    np.testing.assert_allclose(fit.params["Intercept"], -0.40983029, rtol=1e-6)
    assert np.isnan(p[:4]).all() and np.isfinite(p[4:]).all()

    # the rule survives pickling, and new rows are judged by it
    again = pickle.loads(pickle.dumps(fit))
    new = pd.DataFrame({"x": [1.0, 1.0], "d1": [0, 1]})
    with pytest.warns(UserWarning, match=r"d1 != 1"):
        q = again.predict(new)
    assert np.isnan(q[0]) and np.isfinite(q[1])


def test_reference_level_of_a_factor():
    """The design has no column for the level, and predict still knows it."""
    g = np.tile([1, 2, 3], 20)
    x = np.linspace(-1, 1, 60)
    y = np.where(g == 1, 1, (np.arange(60) // 3) % 2)
    frame = pd.DataFrame({"y": y, "x": x, "g": g})
    with pytest.warns(UserWarning, match=r"C\(g\)\[1\] != 0 predicts success"):
        fit = sp.logit("y ~ x + i.g", data=frame)
    rest = sp.logit("y ~ x + i.g", data=frame[frame["g"] > 1])
    assert fit.data_info["nobs"] == 40
    np.testing.assert_allclose(fit.params["x"], rest.params["x"], rtol=1e-9)
    with pytest.warns(UserWarning, match="Stata's rule"):
        p = fit.predict(pd.DataFrame({"x": [0.0, 0.0], "g": [1, 2]}))
    assert np.isnan(p[0]) and np.isfinite(p[1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kept = sp.logit("y ~ x + i.g", data=frame, perfect_prediction="keep")
    assert kept.data_info["nobs"] == 60


# -- margins when the base level itself is left out -------------------------
BASE = pd.read_csv(FIX / "perfect_prediction_base_level.csv")
BASE_REF = pd.read_csv(
    FIX / "perfect_prediction_base_level_Stata.csv", index_col="id", dtype=str
).map(float)


@pytest.fixture(scope="module")
def base_fit():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.logit("y ~ C(g) + x", data=BASE, tol=1e-14)


def _agree(table, estimate, rows, se="se"):
    want = BASE_REF.loc[rows]
    np.testing.assert_allclose(table[estimate], want["b"], rtol=1e-6)
    np.testing.assert_allclose(table[se], want["se"], rtol=1e-6)


def test_margins_after_the_base_level_left_the_fit(base_fit):
    """Level 1, the base, is certain: Stata's margins has levels 2, 3 and 4."""
    assert base_fit.data_info["nobs"] == BASE_REF.loc["N", "b"]
    levels = ["margin:2bn.g", "margin:3.g", "margin:4.g"]
    at = sp.margins_at(base_fit, data=BASE, at={"g": [2, 3, 4]})
    _agree(at, "margin", levels)
    predicted = sp.avg_predictions(base_fit, variables={"g": [2, 3, 4]})
    _agree(predicted, "estimate", levels, se="std_error")
    _agree(
        sp.contrast(base_fit, data=BASE, variable="g"),
        "contrast",
        ["versus2:r3vs2.g", "versus2:r4vs2.g"],
    )
    # averages run over the 363 rows of the fit, not over the 500 given
    _agree(
        sp.margins_at(base_fit, data=BASE, at={"x": [0, 1]}),
        "margin",
        ["atx:1bn._at", "atx:2._at"],
    )
    slope = sp.margins(base_fit, data=BASE).set_index("variable").loc[["x"]]
    _agree(slope, "dy/dx", ["dydx:x"])


def test_no_margin_at_the_level_that_left_the_fit(base_fit):
    """Stata prints "not estimable"; level 4's number came back instead."""
    with pytest.raises(sp.MethodIncompatibility, match=r"C\(g\)\[1\] != 0"):
        sp.margins_at(base_fit, data=BASE, at={"g": [1, 2]})
    with pytest.raises(sp.MethodIncompatibility, match="not estimable"):
        sp.margins(base_fit, data=BASE, at={"g": 1})
    with pytest.raises(sp.MethodIncompatibility, match="not estimable"):
        sp.avg_predictions(base_fit, variables={"g": [1, 2]})
