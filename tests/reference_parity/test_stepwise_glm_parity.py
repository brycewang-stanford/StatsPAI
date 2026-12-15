"""``sp.stepwise(family=..., criterion="aic" | "bic")`` against R ``step(glm)``.

Every move of 36 searches in order, the criterion after each move and the log
likelihood of the final model. Generator: ``_generate_stepwise_glm_R.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"
R = json.loads((FIXTURES / "stepwise_glm_R.json").read_text(encoding="utf-8"))
RUNS = sorted(k for k in R if k != "versions")
LIST = ["x", "z", "b", "w", "x2", "z2", "xz", "wx", "wb", ["g1", "g2"]]
CALLS = {
    "forward": {"method": "forward"},
    "backward": {"method": "backward"},
    "both_empty": {"method": "both"},
    "both_full": {"method": "both", "start": "full"},
    "proxy": {"method": "both"},
}


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIXTURES / "marginaleffects_data.csv")
    d["x2"], d["z2"], d["xz"] = d.x**2, d.z**2, d.x * d.z
    d["wx"], d["wb"] = d.w * d.x, d.w * d.b
    d["g1"], d["g2"] = (d.g == 1).astype(int), (d.g == 2).astype(int)
    d["s"] = 1.6 * d.x - d.z + 0.8 * d.w
    return d


@pytest.mark.parametrize("run", RUNS)
def test_moves_criterion_and_likelihood(data, run):
    ref = R[run]
    result = sp.stepwise(
        data,
        "cnt" if ref["family"] == "poisson" else "y",
        ["s", "x", "z"] if ref["mode"] == "proxy" else LIST,
        family=ref["family"],
        criterion=ref["criterion"],
        verbose=False,
        **CALLS[ref["mode"]],
    )
    h = result.history
    sign = {"add": "+ ", "remove": "- "}
    moves = [
        sign[a] + ("G" if v == "g1 g2" else v) for a, v in zip(h.action, h.variable)
    ]
    assert moves == ref["steps"]
    # both sides fit by maximum likelihood to better than 1e-10
    np.testing.assert_allclose(h[ref["criterion"]], ref["path"][1:], rtol=1e-9)
    np.testing.assert_allclose(
        result.final_model["log_likelihood"], ref["ll"], rtol=1e-9
    )
    terms = {"g1", "g2"} if "G" in ref["terms"] else set()
    assert set(result.selected) == terms | (set(ref["terms"]) - {"G"})


def test_the_fixture_has_a_search_that_adds_and_drops():
    assert R["poisson_aic_proxy"]["steps"] == ["+ s", "+ z", "+ x", "- s"]
