"""``sp.conformal_regression`` and the ``sp.conformal`` dispatcher against R.

Two fixtures, both computed on ``_fixtures/conformal_cfcausal_data.csv``:

``conformal_regression_R.json`` (``_generate_conformal_regression_R.R``),
least squares on the 101 train + calibration rows of the ``wcp`` block:

* jackknife+ at 16 new points and three levels, and in sample for six rows:
  ``predictset::conformal_jackknife(plus = TRUE)``. Compared at 1e-11
  relative (observed 2e-14: StatsPAI gets the 101 leave-one-out fits from
  the hat matrix, the reference refits 101 times).
* CV+ with one row per fold: ``predictset::conformal_cv(n_folds = n)``,
  the same tolerance. With fewer folds the two sides draw different folds;
  those cases are compared with MAPIE on supplied folds in
  ``test_inferences_parity.py``.
* full conformal: ``conformalInference::conformal.pred`` searches 999 trial
  outcomes on ``[-1.25 max|y|, 1.25 max|y|]`` and reports the hull of the
  accepted ones; StatsPAI solves for the end points of the accepted set
  exactly. The reference's ends therefore lie inside ours, by less than
  one grid step (0.0111), except where its grid stops short of the
  interval: the new point with the largest prediction has an upper end
  above the top of the grid, and the reference returns the top of the
  grid there. The brute-force check on a 0.005 grid in
  ``test_linear_model_extensions_parity.py`` is the tighter evidence.

``conformal_cfcausal_R.json`` (``_generate_conformal_cfcausal_R.R``,
``cfcausal`` on supplied splits) pins the split method in
``test_conformal_cfcausal_r_parity.py``. Here the same reference numbers
are reached through ``sp.conformal(kind, ...)``: the dispatcher adds
nothing of its own, so every kind with a reference must return the
reference's numbers to the same 1e-12.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REG = json.loads((FX / "conformal_regression_R.json").read_text(encoding="utf-8"))
CFC = json.loads((FX / "conformal_cfcausal_R.json").read_text(encoding="utf-8"))
SPEC = json.loads((FX / "conformal_cfcausal_spec.json").read_text(encoding="utf-8"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # pandas 4 deprecates the argument
    DATA = pd.read_csv(FX / "conformal_cfcausal_data.csv", float_precision="round_trip")

COLS = ["x1", "x2"]
FORMULA = "y ~ x1 + x2"
PLUS_TOL = 1e-11
SPLIT_TOL = 1e-12

_W = DATA[DATA.block == "wcp"]
_TR, _CA, _TE = (_W[_W.role == r] for r in ("train", "calib", "test"))
_FIT = pd.concat([_TR, _CA]).reset_index(drop=True)


def _num(values) -> np.ndarray:
    return np.array([float(v) for v in np.atleast_1d(values)])


def _assert_band(out: pd.DataFrame, ref: dict, tol: float) -> None:
    for column, key in (("yhat", "point"), ("lower", "lower"), ("upper", "upper")):
        np.testing.assert_allclose(
            out[column].to_numpy(), _num(ref[key]), rtol=tol, atol=tol
        )


def _same(got, ref, tol: float = SPLIT_TOL) -> None:
    got, ref = np.asarray(got, dtype=float), _num(ref)
    assert got.shape == ref.shape
    np.testing.assert_array_equal(np.isinf(got), np.isinf(ref))
    fin = np.isfinite(ref)
    np.testing.assert_allclose(got[fin], ref[fin], rtol=tol, atol=tol)


# ---------------------------------------------------------------------------
# conformal_regression: jackknife+, CV+, full
# ---------------------------------------------------------------------------


def test_fixture_describes_these_rows():
    assert REG["n"] == len(_FIT) == 101
    assert REG["n_test"] == len(_TE) == 16


@pytest.mark.parametrize("alpha", sorted(REG["jackknife_plus"]))
def test_jackknife_plus_equals_predictset(alpha):
    out = sp.conformal_regression(
        FORMULA, _FIT, _TE, method="jackknife+", alpha=float(alpha)
    )
    _assert_band(out, REG["jackknife_plus"][alpha], PLUS_TOL)


def test_jackknife_plus_in_sample_equals_predictset_on_the_other_rows():
    ref = REG["jackknife_plus_in_sample"]
    rows = np.asarray(ref["rows"]) - 1
    out = sp.conformal_regression(FORMULA, _FIT, method="jackknife+", alpha=0.1)
    _assert_band(out.iloc[rows], ref, PLUS_TOL)


def test_cv_plus_with_one_row_per_fold_equals_predictset():
    out = sp.conformal_regression(
        FORMULA, _FIT, _TE, method="cv+", alpha=0.1, folds=len(_FIT), seed=5
    )
    _assert_band(out, REG["cv_plus_one_row_per_fold"], PLUS_TOL)


@pytest.mark.parametrize("alpha", sorted(REG["full"]))
def test_full_conformal_contains_the_grid_search_of_conformal_inference(alpha):
    ref = REG["full"][alpha]
    step = REG["full_grid_step"]
    grid_top = 1.25 * np.abs(_FIT["y"]).max()
    out = sp.conformal_regression(FORMULA, _FIT, _TE, method="full", alpha=float(alpha))
    np.testing.assert_allclose(out["yhat"], _num(ref["point"]), rtol=1e-12)
    lower, upper = _num(ref["lower"]), _num(ref["upper"])
    # the accepted grid points lie inside the exact set ...
    assert (out["lower"].to_numpy() <= lower + 1e-9).all()
    assert (out["upper"].to_numpy() >= upper - 1e-9).all()
    # ... and its ends are within one grid step of the exact ends
    assert (lower - out["lower"].to_numpy() <= step).all()
    inside = upper < grid_top - step
    assert (out["upper"].to_numpy()[inside] - upper[inside] <= step).all()
    # the one point the grid cannot reach: the reference stops at its top
    assert (~inside).sum() == 1
    assert upper[~inside][0] == pytest.approx(grid_top, abs=step)
    assert out["upper"].to_numpy()[~inside][0] > grid_top


# ---------------------------------------------------------------------------
# sp.conformal(kind, ...): the cfcausal numbers through the dispatcher
# ---------------------------------------------------------------------------


class KnownPropensity(ClassifierMixin, BaseEstimator):
    """The data's propensity e(x) = plogis(a + b x1); fit is a no-op."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        x1 = np.asarray(X, dtype=float)[:, 0]
        e = 1.0 / (1.0 + np.exp(-(SPEC["ps_a"] + SPEC["ps_b"] * x1)))
        return np.column_stack([1.0 - e, e])


def _weights(frame: pd.DataFrame) -> np.ndarray:
    return np.exp(SPEC["shift"] * frame["x1"].to_numpy())


@pytest.mark.parametrize(
    "key,alpha,weighted",
    [("plain_a20", 0.20, False), ("weighted_a05", 0.05, True)],
)
def test_dispatcher_weighted_equals_cfcausal(key, alpha, weighted):
    lower, upper, centre = sp.conformal(
        "weighted",
        X_train=_TR[COLS].to_numpy(),
        y_train=_TR["y"].to_numpy(),
        X_calib=_CA[COLS].to_numpy(),
        y_calib=_CA["y"].to_numpy(),
        X_test=_TE[COLS].to_numpy(),
        weights_calib=_weights(_CA) if weighted else None,
        weights_test=_weights(_TE) if weighted else None,
        model=LinearRegression(),
        alpha=alpha,
    )
    ref = CFC["wcp"][key]
    _same(lower, ref["lower"])
    _same(upper, ref["upper"])
    _same(centre, ref["point"])


_CF = DATA[(DATA.block == "cf") & (DATA.role == "data")].copy()
_CF["t"] = _CF["t"].astype(int)
_CFT = DATA[(DATA.block == "cf") & (DATA.role == "test")][COLS].to_numpy()


def _cf_args(key: str) -> dict:
    seed, frac = key.split("_")
    return dict(
        data=_CF,
        y="y",
        treat="t",
        covariates=COLS,
        X_test=_CFT,
        alpha=0.10,
        calib_frac=float(frac),
        model=LinearRegression(),
        propensity_model=KnownPropensity(),
        random_state=int(seed),
    )


@pytest.mark.parametrize("key", sorted(SPEC["cf"]))
def test_dispatcher_counterfactual_and_ite_equal_cfcausal(key):
    ref = CFC["cf"][key]
    res = sp.conformal("counterfactual", **_cf_args(key))
    _same(res.lower_Y1, ref["Y1"]["lower"])
    _same(res.upper_Y1, ref["Y1"]["upper"])
    _same(res.lower_Y0, ref["Y0"]["lower"])
    _same(res.upper_Y0, ref["Y0"]["upper"])
    ite = sp.conformal("ite", **_cf_args(key))
    _same(ite.lower, ref["ite"]["lower"])
    _same(ite.upper, ref["ite"]["upper"])


@pytest.mark.parametrize("key", sorted(SPEC["reg"]))
def test_dispatcher_regression_split_equals_cfcausal(key):
    seed, frac = key.split("_")
    out = sp.conformal(
        "regression",
        formula=FORMULA,
        data=pd.concat([_TR, _CA]),
        method="split",
        newdata=_TE,
        alpha=0.10,
        train_frac=float(frac),
        seed=int(seed),
    )
    ref = CFC["reg"][key]
    _same(out["yhat"], ref["point"])
    _same(out["lower"], ref["lower"])
    _same(out["upper"], ref["upper"])


@pytest.mark.parametrize("key", ["7_0.4_0.2"])  # one case: the call takes 9 s
def test_dispatcher_cate_equals_cfcausal(key):
    seed, frac, alpha = key.split("_")
    rct = DATA[DATA.block == "rct"].copy()
    rct["t"] = rct["t"].astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.conformal(
            "cate",
            data=rct,
            y="y",
            treat="t",
            covariates=COLS,
            model=LinearRegression(),
            alpha=float(alpha),
            calib_fraction=float(frac),
            random_state=int(seed),
        )
    ref = CFC["cate"][key]
    _same(res.model_info["cate"], ref["cate"])
    _same(res.model_info["cate_lower"], ref["lower"])
    _same(res.model_info["cate_upper"], ref["upper"])


@pytest.mark.parametrize("key", sorted(SPEC["dose"]))
@pytest.mark.parametrize("kind", ["continuous", "dose_response"])
def test_dispatcher_continuous_equals_cfcausal(key, kind):
    seed, frac, alpha = key.split("_")
    dose = DATA[(DATA.block == "dose") & (DATA.role == "data")].reset_index(drop=True)
    test = DATA[(DATA.block == "dose") & (DATA.role == "test")].reset_index(drop=True)
    grid = [float(test["t"].iloc[0]), float(test["t"].iloc[3])]
    res = sp.conformal(
        kind,
        data=dose,
        y="y",
        treatment="t",
        covariates=["x1"],
        test_data=test,
        dose_grid=grid,
        alpha=float(alpha),
        estimator=LinearRegression(),
        calibration_frac=float(frac),
        random_state=int(seed),
    )
    ref = CFC["dose"][key]
    _same(res.predictions["prediction"], ref["point"])
    _same(res.predictions["lo"], ref["lower"])
    _same(res.predictions["hi"], ref["upper"])
    # the curve of a test row at that row's own dose is its band
    curves = res.dose_curves
    for row, dose_value in ((0, grid[0]), (3, grid[1])):
        at = curves[(curves.test_idx == row) & (curves.dose == dose_value)].iloc[0]
        assert at["lo"] == pytest.approx(float(ref["lower"][row]), rel=SPLIT_TOL)
        assert at["hi"] == pytest.approx(float(ref["upper"][row]), rel=SPLIT_TOL)
    # one half-width for the whole curve: the split-conformal quantile
    np.testing.assert_allclose(
        (curves["hi"] - curves["lo"]) / 2, res.quantile, rtol=1e-12
    )


def test_dispatcher_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="Unknown conformal kind"):
        sp.conformal("nope")
