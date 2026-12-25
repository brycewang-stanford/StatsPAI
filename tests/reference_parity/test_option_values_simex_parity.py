"""``sp.simex``: probit fits, the curve of the jackknife variance and other
simulation multiples, against R ``simex`` 1.8 on the same draws.

The draws are those of ``test_simex_r_parity.py``; generator
``_fixtures/_generate_option_values_simex_R.R``.
"""

from __future__ import annotations

import importlib
import json
import pathlib
import warnings
from functools import lru_cache
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.measurement_error import _simex_misclass

_FIX = pathlib.Path(__file__).parent / "_fixtures"
_SIMEX = importlib.import_module("statspai.measurement_error.simex")


@lru_cache(maxsize=None)
def _r() -> Dict[str, Any]:
    path = _FIX / "option_values_simex_R.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture()
def data(monkeypatch) -> pd.DataFrame:
    draws = pd.read_csv(_FIX / "simex_det_draws.csv.gz").to_numpy(dtype=float)
    flips = pd.read_csv(_FIX / "simex_det_mc.csv.gz")
    count = {"i": 0}

    def errors(rng, n, p):
        count["i"] += 1
        return draws[:, count["i"] - 1].reshape(n, p)

    def misclassify(values, P_lam, rng):
        count["i"] += 1
        return flips[f"x{count['i'] - 1}"].to_numpy(dtype=float)

    monkeypatch.setattr(_SIMEX, "_pseudo_errors", errors)
    monkeypatch.setattr(_simex_misclass, "misclassify", misclassify)
    d = pd.read_csv(_FIX / "simex_det_data.csv", encoding="utf-8")
    return d.assign(w3=d["w"] + 3.0)


def _same(fit, ref, rtol_b: float, rtol_se: float) -> None:
    rename = {"(Intercept)": "Intercept", "xs1": "xs"}
    names = [rename.get(n, n) for n in ref["names"]]
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=rtol_b)
    np.testing.assert_allclose(fit.std_errors[names], ref["se"], rtol=rtol_se)


_FORMULA = {
    "gaussian": ("y ~ w + z", "w", "gaussian"),
    "gaussian1": ("yb ~ w3", "w3", "gaussian"),
    "poisson1": ("cnt ~ w3", "w3", "poisson"),
    "probit": ("d ~ w + z", "w", "probit"),
    "poisson": ("cnt ~ w + z", "w", "poisson"),
}


@pytest.mark.parametrize("key", [k for k in _r() if not k.startswith("mc_")])
def test_simex(data, key: str) -> None:
    model, curve, jackknife, grid = key.split("_")
    formula, variable, family = _FORMULA[model]
    lambdas = (0.5, 1.0, 1.5, 2.0) if grid == "default" else (0.25, 0.75, 1.25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.simex(
            formula,
            data,
            error_sd={variable: 0.5},
            family=family,
            lambdas=lambdas,
            B=20,
            extrapolant=curve,
            jackknife_extrapolant=jackknife,
        )
    # probit scoring converges linearly in R
    _same(fit, _r()[key], 1e-8, 1e-6)
    if jackknife == "nonlinear":  # what the package prints: nls at 1e-5
        np.testing.assert_allclose(fit.std_errors, _r()[key]["se_package"], rtol=5e-6)


@pytest.mark.parametrize("jackknife", ["quadratic", "linear", "loglinear"])
def test_mcsimex_jackknife_curve(data, jackknife: str) -> None:
    fit = sp.simex(
        "db ~ xs + z",
        data,
        misclassification={"xs": [[0.85, 0.10], [0.15, 0.90]]},
        family="logit",
        B=20,
        jackknife_extrapolant=jackknife,
    )
    _same(fit, _r()[f"mc_logit_{jackknife}"], 1e-10, 1e-7)
