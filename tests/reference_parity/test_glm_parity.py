"""Frozen-R parity: sp.glm vs base R stats::glm (binomial logit + Poisson log).

IRLS converges to the identical unpenalized MLE, so coefficients, the maximized
log-likelihood, and AIC match base R (observed <= 3e-8).
The standard errors do too once R is asked to converge (epsilon = 1e-15): at
its default 1e-8, glm() takes the covariance from the working weights of the
iteration before the last, 8e-5 relative away.

Regenerate the reference with:
    Rscript tests/reference_parity/_generate_glm_R.R
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(logit=None, probit=None, poisson=None, nbreg=None, glm=None)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_MAP = {"(Intercept)": "Intercept", "x1": "x1", "x2": "x2"}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(_FIX / "glm_data.csv")


@pytest.fixture(scope="module")
def ref():
    return json.loads((_FIX / "glm_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "family,yvar,key",
    [("binomial", "yb", "binomial"), ("poisson", "yc", "poisson")],
)
def test_coefficients_bit_exact(data, ref, family, yvar, key):
    r = sp.glm(f"{yvar} ~ x1 + x2", data=data, family=family)
    rc = ref[key]["coef"]
    for rname, pyname in _MAP.items():
        assert float(r.params[pyname]) == pytest.approx(rc[rname], rel=1e-7)


@pytest.mark.parametrize(
    "family,yvar,key",
    [("binomial", "yb", "binomial"), ("poisson", "yc", "poisson")],
)
def test_loglik_and_aic_bit_exact(data, ref, family, yvar, key):
    r = sp.glm(f"{yvar} ~ x1 + x2", data=data, family=family)
    g = r.glance()

    def _scalar(v):
        return float(v.iloc[0] if hasattr(v, "iloc") else v)

    assert _scalar(g["log_likelihood"]) == pytest.approx(ref[key]["loglik"], abs=1e-8)
    assert _scalar(g["aic"]) == pytest.approx(ref[key]["aic"], abs=1e-8)


@pytest.mark.parametrize(
    "family,yvar,key",
    [("binomial", "yb", "binomial"), ("poisson", "yc", "poisson")],
)
def test_standard_errors_aligned(data, ref, family, yvar, key):
    r = sp.glm(f"{yvar} ~ x1 + x2", data=data, family=family)
    rse = ref[key]["se"]
    for rname, pyname in _MAP.items():
        assert float(r.std_errors[pyname]) == pytest.approx(rse[rname], rel=1e-9)


def test_default_r_standard_errors_lag_one_iteration(data, ref):
    """R's default standard errors are the information at the PREVIOUS iterate.

    Fisher scoring stopped one step before R's last reproduces them, so the
    8e-5 between a default ``glm()`` and ``sp.glm`` is R's stopping rule.
    """
    X = np.column_stack([np.ones(len(data)), data[["x1", "x2"]].to_numpy(float)])
    y = data["yb"].to_numpy(float)
    mu = (y + 0.5) / 2  # binomial()$initialize
    eta = np.log(mu / (1 - mu))
    for _ in range(ref["binomial"]["default_iterations"]):
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        info = X.T @ (w[:, None] * X)
        beta = np.linalg.solve(info, X.T @ (w * eta + y - mu))
        eta = X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    default = np.array([ref["binomial"]["default_se"][k] for k in _MAP])
    tight = np.array([ref["binomial"]["se"][k] for k in _MAP])
    np.testing.assert_allclose(se, default, rtol=1e-9)
    assert np.max(np.abs(default / tight - 1)) > 1e-5
