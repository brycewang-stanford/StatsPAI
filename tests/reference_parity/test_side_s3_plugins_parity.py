"""Stata side of ``sp.svm`` and ``sp.simex``, first compared with R e1071 and
simex.

Reference: ``svmachines`` (Stata Journal st0461, LIBSVM 3.25) and ``simex``
(the merror package of Hardin, Schmiediche and Carroll).
``_fixtures/_generate_side_s3_plugins.do`` writes the fixture; both commands
are Intel plugins.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s3_plugins_Stata.csv", index_col="key")["value"]
X = ["a", "b", "c"]
KERNELS = {"rbf": "radial", "linear": "linear", "poly": "polynomial"}


def close(ours, ref, rtol=1e-6, atol=1e-8):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def column(key):
    return np.array([S[f"{key}.{i}"] for i in range(1, 41)])


@pytest.mark.parametrize("kernel", [*KERNELS, "sigmoid"])
@pytest.mark.parametrize("scale", [False, True])
def test_svm_matches_svmachines(scale, kernel):
    d = pd.read_csv(FIX / "ml_R_data.csv")
    key = f"svm.{'scaled' if scale else 'raw'}.{kernel}"
    options = {"kernel": KERNELS.get(kernel, kernel), "cost": 2, "tol": 1e-9}
    if kernel != "linear":
        options["gamma"] = 0.4
    if kernel in ("poly", "sigmoid"):
        options["coef0"] = 0.1
    options["scale"] = scale
    reg = sp.svm(d, "y", X, **options)
    fitted = reg.predict(d)[:40]
    if scale:  # Stata was given the standardised outcome
        fitted = (fitted - d["y"].mean()) / d["y"].std()
    # LIBSVM stops at a violation of 1e-9 of the optimality conditions
    close(fitted, column(f"{key}.reg"), atol=1e-7)
    assert reg.n_support == S[f"{key}.reg.nsv"]
    two = sp.svm(d, "k", X, task="classification", **options)
    close(two.decision_function(d).iloc[:40, 0], column(f"{key}.two"), atol=1e-7)
    assert two.n_support == S[f"{key}.two.nsv"]
    # Stata takes the classes in order of appearance, u z v; the sigmoid kernel is
    # not positive definite and the end point depends on that order
    d["g"] = d["g"].map({"u": "1", "z": "2", "v": "3"})
    three = sp.svm(d, "g", X, **options)
    score = three.decision_function(d).iloc[:40]
    for pair, name in (("1_3", "1/2"), ("1_2", "1/3"), ("3_2", "2/3")):
        close(score[name], column(f"{key}.three{pair}"), atol=1e-7)
    assert three.n_support == S[f"{key}.three.nsv"]
    theirs = [{1: "1", 3: "2", 2: "3"}[i] for i in column(f"{key}.class")]
    assert three.predict(d)[:40].tolist() == theirs


@pytest.mark.parametrize("extrapolant", ["quadratic", "linear"])
@pytest.mark.parametrize(
    "family, stata, y",
    [
        ("gaussian", "gaussian", "y"),
        ("logit", "binomial", "d"),
        ("poisson",) * 2 + ("cnt",),
    ],
)
def test_simex_matches_stata_simex(family, stata, y, extrapolant):
    """The naive fit is deterministic. The simulated part of the path uses 20000
    samples in Stata and 10 x 500 here, compared in standard errors of the
    difference; so is the extrapolated estimate."""
    d = pd.read_csv(FIX / "simex_det_data.csv")
    keys = S[S.index.str.startswith(f"simex.{stata}.{extrapolant}.")]
    # rows: theta = -1 (the estimate), 0, .5, 1, 1.5, 2; columns: z, w, constant
    ref = keys.to_numpy().reshape(6, 4)[:, 1:]
    runs = []
    for seed in range(10):
        fit = sp.simex(
            f"{y} ~ z + w",
            d,
            error_sd={"w": 0.5},
            family=family,
            B=500,
            extrapolant=extrapolant,
            seed=seed,
        )
        order = ["z", "w", "Intercept"]
        runs.append(np.vstack([fit.params[order], fit.model_info["path"][order]]))
    runs = np.array(runs)
    close(runs[0][1], ref[1])
    se = runs.std(axis=0, ddof=1) * np.sqrt(1 / 10 + 500 / 20000)
    simulated = [0, 2, 3, 4, 5]
    z = (runs.mean(axis=0) - ref)[simulated] / se[simulated]
    # 15 comparisons, t(9): two-sided 0.1% each
    assert np.abs(z).max() < 4.8, z
    # the extrapolation of Stata's own path, by least squares as ours
    theta = np.array([0, 0.5, 1, 1.5, 2])
    design = np.vander(theta, 3 if extrapolant == "quadratic" else 2)
    at = np.vander([-1.0], design.shape[1])
    close((at @ np.linalg.lstsq(design, ref[1:], rcond=None)[0])[0], ref[0])
    ours = (at @ np.linalg.lstsq(design, runs[0][1:], rcond=None)[0])[0]
    close(ours, runs[0][0])
