"""``sp.qte(parity=)`` and ``sp.dist_iv(method='aai')``: truths and refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)


def _compliers(n, seed):
    """60% compliers, 20% always-, 20% never-takers; compliers' conditional
    quantile effect is 1 + .5 z_tau."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.4 * x))).astype(float)
    kind = rng.choice(3, n, p=[0.6, 0.2, 0.2])
    d = np.where(kind == 0, z, (kind == 1).astype(float))
    e = rng.normal(size=n) + 0.8 * (kind == 1) - 0.5 * (kind == 2)
    y = 1 + 0.5 * x + d + (1 + 0.5 * d) * e
    return pd.DataFrame({"y": y, "d": d, "z": z, "x": x})


def test_aai_recovers_the_complier_quantile_effects():
    df = _compliers(20_000, 0)
    res = sp.dist_iv(df, "y", "d", "z", ["x"], [0.25, 0.5, 0.75], method="aai")
    truth = 1 + 0.5 * np.array([-0.6745, 0.0, 0.6745])
    assert (np.abs(res.late_q - truth) < 4 * res.se_q).all()
    assert (res.se_q < 0.06).all()
    assert res.complier_share == pytest.approx(0.6, abs=0.02)
    slope = res.coefficients.query("term == 'x'")["estimate"]
    np.testing.assert_allclose(slope, 0.5, atol=0.06)
    # quantile regression without the instrument is biased by the types
    naive = sp.qreg(df, "y ~ d + x", quantile=0.5)
    assert naive.params["d"] - truth[1] > 0.3
    assert len(res.to_frame()) == 3 and "Abadie, Angrist" in res.summary()


def test_aai_standard_errors_match_the_spread():
    est, se = [], []
    for seed in range(150):
        r = sp.dist_iv(_compliers(800, seed), "y", "d", "z", ["x"], [0.5], method="aai")
        est.append(r.late_q[0])
        se.append(r.se_q[0])
    # 150 samples: the spread is known to 6 percent
    assert np.mean(se) / np.std(est, ddof=1) == pytest.approx(1.05, abs=0.2)


def test_aai_without_covariates_and_without_standard_errors():
    df = _compliers(4000, 1)
    res = sp.dist_iv(df, "y", "d", "z", None, [0.5], method="aai", se="none")
    assert np.isnan(res.se_q).all()
    # intercept and slope saturate the model: the unconditional estimator
    plain = sp.dist_iv(df, "y", "d", "z", None, [0.5], se="none")
    assert res.late_q[0] == pytest.approx(plain.late_q[0], abs=0.15)


def test_aai_refusals():
    df = _compliers(400, 2)
    with pytest.raises(MethodIncompatibility, match="method"):
        sp.dist_iv(df, "y", "d", "z", ["x"], method="late")
    with pytest.raises(MethodIncompatibility, match="trim"):
        sp.dist_iv(df, "y", "d", "z", ["x"], trim=0.01)
    with pytest.raises(MethodIncompatibility, match="trim"):
        sp.dist_iv(df, "y", "d", "z", ["x"], method="aai", trim=0.6)
    with pytest.raises(IdentificationFailure, match="collinear"):
        sp.dist_iv(df.assign(x2=2 * df["x"]), "y", "d", "z", ["x", "x2"], method="aai")
    with pytest.raises(IdentificationFailure, match="complier share"):
        sp.dist_iv(df.assign(z=1 - df["z"]), "y", "d", "z", ["x"], method="aai")
    steep = df.assign(z=(df["x"] > 0) * 1.0)
    steep.loc[:20, "z"] = 1 - steep.loc[:20, "z"]
    with pytest.raises(DataInsufficient, match="trimming"):
        sp.dist_iv(steep, "y", "d", "z", ["x"], method="aai", trim=0.499)


def test_weak_first_stage_warns():
    df = _compliers(400, 2)
    rng = np.random.default_rng(5)
    arm = np.sort(df["d"].to_numpy())  # 1 in 50 compliers
    df = df.assign(d=arm)
    noise = np.where(rng.uniform(size=400) < 0.02, arm, rng.integers(0, 2, 400))
    with pytest.warns(UserWarning, match="weak first stage"):
        sp.dist_iv(df.assign(z=noise), "y", "d", "z", None, [0.5], method="aai")


def _selection(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-1.2 * x))).astype(int)
    return pd.DataFrame({"y": x + d + rng.normal(size=n), "d": d, "x": x})


def test_firpo_stata_weights_share_the_limit_and_have_right_errors():
    big = _selection(40_000, 0)
    kw = dict(controls=["x"], quantiles=[0.25, 0.5, 0.75], se="analytic")
    for parity in (None, "stata"):
        res = sp.qte(big, "y", "d", parity=parity, **kw)
        assert (np.abs(res.effects - 1) < 4 * res.se).all()
        assert (res.se < 0.04).all()
    est, se = [], []
    for seed in range(150):
        r = sp.qte(_selection(600, seed), "y", "d", parity="stata", **kw)
        est.append(r.effects)
        se.append(r.se)
    ratio = np.mean(se, axis=0) / np.std(est, axis=0, ddof=1)
    assert (np.abs(ratio - 1.05) < 0.2).all(), ratio


def test_firpo_stata_bootstrap_uses_the_same_weights():
    df = _selection(500, 4)
    kw = dict(controls=["x"], quantiles=[0.5], n_boot=100)
    res = sp.qte(df, "y", "d", parity="stata", se="bootstrap", **kw)
    point = sp.qte(df, "y", "d", parity="stata", se="analytic", **kw)
    assert res.effects[0] == point.effects[0] and 0 < res.se[0] < 0.5
    assert res.model_info["parity"] == "stata"
    # a constant score has no shift: without controls nothing changes
    one = sp.qte(df, "y", "d", quantiles=[0.3, 0.6], parity="stata")
    two = sp.qte(df, "y", "d", quantiles=[0.3, 0.6])
    np.testing.assert_array_equal(one.effects, two.effects)


def test_firpo_parity_refusals():
    df = _selection(200, 0)
    with pytest.raises(MethodIncompatibility, match="parity"):
        sp.qte(df, "y", "d", parity="r")
    with pytest.raises(MethodIncompatibility, match="ivqte"):
        sp.qte(df, "y", "d", method="firpo_qtt", parity="stata")
