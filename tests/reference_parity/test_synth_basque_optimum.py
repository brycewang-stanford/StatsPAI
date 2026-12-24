"""Basque synthetic control: why Stata and R report another gap (module 07).

Every pre-treatment outcome is a special predictor, so the predictor weights
V can put the fit on the pre-period least-squares problem itself and the best
donor weights are its minimiser on the simplex. That minimiser is unique
(three active donors of full rank, every other donor with a strictly positive
multiplier). ``sp.synth`` returns it. Stata's ``synth`` returns the same
weights rounded to three decimals and computes its gap from them. R's
``Synth`` stops its optimiser at weights with a larger pre-period loss.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

import statspai as sp

_TESTS = Path(__file__).resolve().parents[1]


def _rows(side: str) -> Dict[str, float]:
    folder = "stata_parity" if side == "Stata" else "r_parity"
    path = _TESTS / folder / "results" / f"07_scm_{side}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return {r["statistic"]: r["estimate"] for r in rows}


@pytest.fixture(scope="module")
def problem():
    panel = pd.read_csv(_TESTS / "r_parity" / "data" / "07_scm.csv")
    wide = panel.pivot(index="year", columns="region", values="gdppc")
    y = wide.pop("Basque Country").to_numpy()
    X, pre = wide.to_numpy(), wide.index.to_numpy() < 1970
    # Sum-to-one by a heavily weighted extra row of a non-negative LS problem.
    scale = 1e5
    w, _ = nnls(
        np.vstack([X[pre], scale * np.ones(X.shape[1])]),
        np.append(y[pre], scale),
        maxiter=100_000,
    )
    return y, X, pre, list(wide.columns), w / w.sum()


def _gap_and_rmse(problem, w):
    y, X, pre = problem[:3]
    gap = y - X @ w
    return gap[~pre].mean(), np.sqrt(np.mean(gap[pre] ** 2))


def _weights(problem, side: str) -> np.ndarray:
    rows = _rows(side)
    return np.array([rows[f"weight_{unit}"] for unit in problem[3]])


def test_the_optimum_is_unique(problem):
    y, X, pre, _, w = problem
    active = w > 1e-8
    assert active.sum() == 3
    assert np.linalg.matrix_rank(X[pre][:, active]) == 3
    grad = X[pre].T @ (X[pre] @ w - y[pre])
    multiplier = grad - grad[active].mean()
    assert np.abs(multiplier[active]).max() < 1e-6
    assert multiplier[~active].min() > 1e-3


def test_native_result_is_the_optimum(problem):
    """Module 07's call, run here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.synth(
            pd.read_csv(_TESTS / "r_parity" / "data" / "07_scm.csv"),
            outcome="gdppc",
            unit="region",
            time="year",
            treated_unit="Basque Country",
            treatment_time=1970,
            method="classic",
            backend="native",
            special_predictors=[("gdppc", yr, "mean") for yr in range(1955, 1970)],
            v_method="nested",
            placebo=False,
        )
    table = fit.model_info["weights"].set_index("unit")["weight"]
    w = table.reindex(problem[3]).fillna(0.0).to_numpy()
    np.testing.assert_allclose(w, problem[4], atol=1e-6)
    gap, _ = _gap_and_rmse(problem, problem[4])
    np.testing.assert_allclose(fit.estimate, gap, rtol=1e-6)


def test_stata_is_the_optimum_rounded_to_three_decimals(problem):
    rounded = np.round(problem[4], 3)
    np.testing.assert_allclose(_weights(problem, "Stata"), rounded, atol=1e-12)
    gap, rmse = _gap_and_rmse(problem, rounded)
    rows = _rows("Stata")
    np.testing.assert_allclose(rows["avg_post_gap"], gap, rtol=1e-9)
    np.testing.assert_allclose(rows["pre_treatment_rmse"], rmse, rtol=1e-9)


def test_r_stops_short_of_the_optimum(problem):
    """R's gap is the gap of R's weights, and those weights fit worse."""
    gap, rmse = _gap_and_rmse(problem, _weights(problem, "R"))
    rows = _rows("R")
    np.testing.assert_allclose(rows["avg_post_gap"], gap, rtol=1e-9)
    np.testing.assert_allclose(rows["pre_treatment_rmse"], rmse, rtol=1e-9)
    assert rmse > _gap_and_rmse(problem, problem[4])[1] * 1.001
