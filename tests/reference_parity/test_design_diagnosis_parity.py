"""``sp.diagnose_design`` against R ``DeclareDesign`` 2.0.0."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "design_diagnosis_R.json").read_text(encoding="utf-8"))
SHARED = [
    "mean_estimand",
    "mean_estimate",
    "bias",
    "sd_estimate",
    "rmse",
    "power",
    "coverage",
]


def _rows(part):
    return [r for r in REF[part] if "estimator" in r]


def test_diagnosands_of_the_same_simulations():
    sims = pd.read_csv(FIX / "design_diagnosis_sims.csv").dropna(subset=["estimate"])
    sims = sims.rename(
        columns={
            "std.error": "std_error",
            "p.value": "pvalue",
            "conf.low": "ci_lower",
            "conf.high": "ci_upper",
        }
    )
    table = sp.diagnose_design(sims).table.set_index(["design", "estimator"])
    assert len(table) == len(_rows("small")) == 4
    for row in _rows("small"):
        mine = table.loc[(row["design"], row["estimator"])]
        for name in SHARED:
            # the simulations were written with 15 digits
            assert mine[name] == pytest.approx(row[name], abs=1e-13, rel=1e-12)


def _model(rng, n, tau):
    x, u = rng.normal(size=(2, n))
    base = 0.8 * x + u
    return pd.DataFrame({"X": x, "Y0": base, "Y1": base + tau * (1 + 0.3 * x)})


def _ols_hc2(columns):
    def fit(data):
        x = np.column_stack([np.ones(len(data)), data[columns].to_numpy(float)])
        y = data["Y"].to_numpy()
        bread = np.linalg.inv(x.T @ x)
        b = bread @ x.T @ y
        h = np.einsum("ij,jk,ik->i", x, bread, x)
        score = x * ((y - x @ b) / np.sqrt(1 - h))[:, None]
        se = np.sqrt((bread @ score.T @ score @ bread)[1, 1])
        df = len(y) - x.shape[1]
        half = stats.t.ppf(0.975, df) * se
        return {
            "estimate": b[1],
            "std_error": se,
            "ci_lower": b[1] - half,
            "ci_upper": b[1] + half,
            "pvalue": 2 * stats.t.sf(abs(b[1] / se), df),
        }

    return fit


def _design(estimator):
    return sp.declare_design(
        _model,
        {"ATE": "Y1 - Y0"},
        estimator,
        assignment={"prob": [0.6, 0.4]},
        measurement={"Y": ("Y0", "Y1")},
        n=60,
        tau=0.3,
    )


def test_own_draws_of_the_same_design():
    quick = _design({"plain": _ols_hc2(["Z"]), "adjusted": _ols_hc2(["Z", "X"])})
    res = sp.diagnose_design(quick, sims=600, seed=20261214)
    table = res.table.set_index("estimator")
    for row in _rows("big"):
        mine = table.loc[row["estimator"]]
        for name in SHARED:
            error = np.hypot(mine[f"mcse_{name}"], row[f"se({name})"])
            # 14 comparisons of independent simulations, fixed seed
            assert abs(mine[name] - row[name]) < 3.0 * error, name


def test_formula_estimators_are_hc2_regressions():
    by_formula = _design({"plain": "Y ~ Z", "adjusted": "Y ~ Z + X"}).run(seed=3)
    by_hand = _design({"plain": _ols_hc2(["Z"]), "adjusted": _ols_hc2(["Z", "X"])}).run(
        seed=3
    )
    cols = ["estimate", "std_error", "ci_lower", "ci_upper", "pvalue", "estimand"]
    np.testing.assert_allclose(by_formula[cols], by_hand[cols], rtol=1e-9)
