"""Known-truth tests of ``sp.g_estimation(se_method='sandwich')``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _draw(rng, n):
    x1 = rng.normal(size=n)
    a1 = rng.binomial(1, 1 / (1 + np.exp(-0.6 * x1)))
    x2 = 0.5 * x1 + 0.4 * a1 + rng.normal(size=n)
    a2 = rng.binomial(1, 1 / (1 + np.exp(-(0.5 * x2 - 0.4 * a1))))
    y = x1 + x2 + 1.0 * a1 + 0.5 * a2 + rng.normal(size=n) * (1 + 0.5 * np.abs(x1))
    return pd.DataFrame(dict(y=y, x1=x1, a1=a1, x2=x2, a2=a2))


KW = dict(
    treatments=["a1", "a2"],
    covariates_by_stage=[["x1"], ["x1", "a1", "x2"]],
)
TRUTH = np.array([1.4, 0.5])  # the first stage also works through x2


def test_coverage():
    """250 draws, 95% intervals: the binomial standard error is 1.4 points."""
    rng = np.random.default_rng(11)
    hit, est, se = np.zeros(3), [], []
    for _ in range(250):
        res = sp.g_estimation(_draw(rng, 300), "y", se_method="sandwich", **KW)
        b, s = res.detail["blip_estimate"].to_numpy(), res.detail["se"].to_numpy()
        hit[:2] += np.abs(b - TRUTH) < 1.96 * s
        hit[2] += res.ci[0] < TRUTH.sum() < res.ci[1]
        est.append(b)
        se.append(s)
    assert np.all(np.abs(hit / 250 - 0.95) < 0.045)
    # Monte Carlo error of a standard deviation from 250 draws: 4.5%
    assert np.mean(se, axis=0) == pytest.approx(np.std(est, axis=0), rel=0.15)


def test_bootstrap_agrees_and_the_estimate_is_the_same():
    df = _draw(np.random.default_rng(3), 400)
    mods = [["x1"], ["x2"]]
    exact = sp.g_estimation(df, "y", effect_modifiers=mods, se_method="sandwich", **KW)
    boot = sp.g_estimation(df, "y", effect_modifiers=mods, n_bootstrap=400, **KW)
    assert exact.estimate == boot.estimate
    assert exact.se == pytest.approx(boot.se, rel=0.15)
    for a, b in zip(exact.model_info["blip_se"], boot.model_info["blip_se"]):
        assert list(a.values()) == pytest.approx(list(b.values()), rel=0.15)


def test_linear_propensity_is_ols_with_hc0():
    """With a linear treatment model on the same covariates the blip is an
    OLS coefficient, and the stacked sandwich reduces to its HC0 error."""
    df = _draw(np.random.default_rng(4), 250)
    res = sp.g_estimation(
        df,
        "y",
        ["a2"],
        [["x1", "a1", "x2"]],
        propensity_model="linear",
        se_method="sandwich",
    )
    X = np.column_stack([np.ones(250), df[["x1", "a1", "x2", "a2"]]])
    XX = np.linalg.inv(X.T @ X)
    b = XX @ X.T @ df.y
    u = X * (df.y.to_numpy() - X @ b)[:, None]
    assert res.estimate == pytest.approx(b[-1], rel=1e-10)
    assert res.se == pytest.approx(np.sqrt((XX @ u.T @ u @ XX)[-1, -1]), rel=1e-10)


def test_integer_weights_equal_repeated_rows_up_to_the_meat():
    """A weight of two doubles the score of a row; two copies of the row add
    two scores. The estimates agree, and the weighted error squares the
    doubled score, so it is the error clustered on the copies."""
    df = _draw(np.random.default_rng(5), 200).assign(w=np.tile([1.0, 2.0], 100))
    res = sp.g_estimation(df, "y", weights="w", se_method="sandwich", **KW)
    twice = df.loc[df.index.repeat(df.w.astype(int))]
    plain = sp.g_estimation(twice, "y", se_method="sandwich", **KW)
    assert res.estimate == pytest.approx(plain.estimate, rel=1e-9)
    ones = sp.g_estimation(
        df.assign(w=3.0), "y", weights="w", se_method="sandwich", **KW
    )
    none = sp.g_estimation(df, "y", se_method="sandwich", **KW)
    assert ones.se == pytest.approx(none.se, rel=1e-9)


def test_repeated_covariate_changes_nothing():
    df = _draw(np.random.default_rng(6), 200)
    df["copy"] = 2 * df.x1
    a = sp.g_estimation(df, "y", ["a1"], [["x1"]], se_method="sandwich")
    b = sp.g_estimation(df, "y", ["a1"], [["x1", "copy"]], se_method="sandwich")
    assert (b.estimate, b.se) == pytest.approx((a.estimate, a.se), rel=1e-9)


def test_bad_option():
    df = _draw(np.random.default_rng(7), 50)
    with pytest.raises(MethodIncompatibility, match="se_method"):
        sp.g_estimation(df, "y", se_method="robust", **KW)
