"""sp.fit_scm against dowhy.gcm (0.14) on one model.

Reference numbers: _fixtures/_generate_fit_scm.py. Counterfactuals are
deterministic in both packages. Arrow strengths, scores and attributions
are Monte Carlo there; the fixture holds the mean over repeated calls and
its standard error, which set the tolerances.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "fit_scm_dowhy.json").read_text(
        encoding="utf-8"
    )
)
OLD, NEW, ROWS = (pd.DataFrame(REF[k]) for k in ("old", "new", "rows"))
GRAPH = "z -> x -> m -> y; z -> y; x -> y"


@pytest.fixture(scope="module")
def scm():
    return sp.fit_scm(OLD, GRAPH)


def square():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    return make_pipeline(PolynomialFeatures(2), LinearRegression())


@pytest.mark.parametrize("name", ["linear", "square"])
def test_counterfactuals(name):
    fitted = sp.fit_scm(
        OLD, GRAPH, regressor="linear" if name == "linear" else square()
    )
    actions = {
        "set": {"x": 1.5},
        "shift": {"x": lambda v: v + 1, "m": 0.2},
    }
    for key, do in actions.items():
        ref = pd.DataFrame(REF["counterfactual"][name][key])
        ours = fitted.counterfactual(ROWS, do)
        np.testing.assert_allclose(ours, ref[ours.columns], atol=1e-10)


def test_arrow_strength(scm):
    ours = scm.arrow_strength("y").set_index("parent")["strength"]
    for p, ref in REF["arrow_strength"].items():
        # 4 standard errors, plus 1 percent: dowhy subsamples the parents
        tol = 4 * ref["se"] + 0.01 * ref["mean"]
        assert ours[p] == pytest.approx(ref["mean"], abs=tol)


def test_anomaly_scores(scm):
    ours = scm.anomaly_scores(ROWS)
    for v, ref in REF["anomaly_scores"].items():
        # dowhy draws the reference noise, 3,000 draws at a time; a score s
        # is the log of a tail with exp(-s) * 3000 / 2 draws in it, so the
        # comparison stops at the scores that tail can resolve
        mean, se = np.array(ref["mean"]), np.array(ref["se"])
        seen = mean < 4
        np.testing.assert_array_less(
            np.abs(ours[v].to_numpy() - mean)[seen], (4 * se + 0.05)[seen]
        )


def test_attribution_of_an_outlier(scm):
    ours = scm.attribute_anomaly(ROWS.iloc[:2], "y", n=20000)
    for v, ref in REF["attribute_anomalies"].items():
        mean, se = np.array(ref["mean"]), np.array(ref["se"])
        np.testing.assert_array_less(np.abs(ours[v] - mean), 4 * se + 0.05)


def test_distribution_change(scm):
    ours = scm.distribution_change(NEW, "y").set_index("node")["contribution"]
    for v, ref in REF["distribution_change"].items():
        assert ours[v] == pytest.approx(ref["mean"], abs=4 * ref["se"] + 0.01)
