"""Weighting and matching option values against R: the three target
populations and the entropy objective of ``sp.sbw``, Euclidean optimal pairs.

References (``_fixtures/_generate_option_values_matching_R.R``): sbw 1.2
(quadprog), optweight (``norm = "entropy"``) and optmatch.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_matching_R.json").read_text(encoding="utf-8"))
X = ["x1", "x2", "x3"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_matching.csv")


@pytest.mark.parametrize("cell", sorted(R["sbw"]))
def test_sbw_targets(d, cell):
    estimand, scale, delta = cell.split("_")
    delta = float(delta)
    if estimand == "ate":
        # the target is the whole sample: its standard deviations
        scale, delta = "raw", (delta * d[X].std()).tolist()
    fit = sp.sbw(
        d,
        treat="t",
        covariates=X,
        y="y",
        estimand=estimand,
        tolerance_scale=scale,
        delta=delta,
    )
    assert fit.estimate == pytest.approx(R["sbw"][cell], rel=1e-6)


@pytest.mark.parametrize("estimand", ["att", "atc", "ate"])
def test_sbw_entropy(d, estimand):
    fit = sp.sbw(
        d,
        treat="t",
        covariates=X,
        y="y",
        estimand=estimand,
        objective="entropy",
        tolerance_scale="raw",
        delta=(0.05 * d[X].std()).tolist(),
    )
    assert fit.estimate == pytest.approx(R["entropy"][estimand.upper()], rel=1e-6)


def test_optimal_match_euclidean(d):
    fit = sp.optimal_match(
        d, treatment="t", outcome="y", covariates=X, metric="euclidean"
    )
    assert fit.ate == pytest.approx(R["pairs"]["att"], rel=1e-9)
