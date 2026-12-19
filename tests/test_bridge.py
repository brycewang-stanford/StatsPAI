"""Smoke tests for sp.bridge() — six bridging theorems."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture
def small_panel():
    rng = np.random.default_rng(0)
    n_units, n_time = 8, 10
    units = []
    for u in range(n_units):
        treated = u == 0
        for t in range(n_time):
            post = t >= 5
            y = (
                u * 0.5
                + t * 0.2
                + (3.0 if treated and post else 0.0)
                + rng.standard_normal()
            )
            units.append({"unit": f"u{u}", "time": t, "y": y, "treated": int(treated)})
    return pd.DataFrame(units)


@pytest.fixture
def cross_section():
    rng = np.random.default_rng(1)
    n = 400
    X = rng.standard_normal((n, 3))
    ps = 1.0 / (1.0 + np.exp(-X[:, 0]))
    D = (rng.uniform(size=n) < ps).astype(int)
    Y = X[:, 0] + X[:, 1] + 2.0 * D + rng.standard_normal(n)
    return pd.DataFrame(
        {
            "y": Y,
            "treat": D,
            "x1": X[:, 0],
            "x2": X[:, 1],
            "x3": X[:, 2],
        }
    )


def test_bridge_did_sc(small_panel):
    res = sp.bridge(
        kind="did_sc",
        data=small_panel,
        y="y",
        unit="unit",
        time="time",
        treated_unit="u0",
        treatment_time=5,
    )
    assert isinstance(res, sp.BridgeResult)
    assert res.kind == "did_sc"
    # Both paths should be in the right ballpark (true effect = 3.0)
    assert 0.5 < res.estimate_dr < 5.5
    assert "AGREE" in res.summary() or "DISAGREE" in res.summary()


def test_bridge_cb_ipw(cross_section):
    res = sp.bridge(
        kind="cb_ipw",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    # True ATE = 2.0
    assert 1.0 < res.estimate_dr < 3.0


def test_bridge_ewm_cate(cross_section):
    res = sp.bridge(
        kind="ewm_cate",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    assert np.isfinite(res.estimate_dr)


def test_bridge_dr_calib(cross_section):
    res = sp.bridge(
        kind="dr_calib",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    assert 1.0 < res.estimate_dr < 3.0


def test_bridge_surrogate_pci(cross_section):
    df = cross_section.copy()
    df["s1"] = df["y"] * 0.6 + np.random.default_rng(2).standard_normal(len(df))
    res = sp.bridge(
        kind="surrogate_pci",
        data=df,
        long_term="y",
        short_term=["s1"],
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    assert np.isfinite(res.estimate_dr)


def test_bridge_kink_rdd():
    rng = np.random.default_rng(7)
    n = 800
    R = rng.uniform(-1, 1, size=n)
    Y = np.where(R > 0, 1.5 * R, 0.5 * R) + 0.1 * rng.standard_normal(n)
    df = pd.DataFrame({"y": Y, "r": R})
    res = sp.bridge(
        kind="kink_rdd",
        data=df,
        y="y",
        running="r",
        cutoff=0.0,
        bandwidth=0.6,
    )
    assert isinstance(res, sp.BridgeResult)
    # RKD slope-jump should be near 1.0 (= 1.5 - 0.5)
    assert 0.3 < abs(res.estimate_a) < 2.0


def test_bridge_unknown_kind_raises():
    with pytest.raises(ValueError, match="Unknown bridge"):
        sp.bridge(kind="not_a_bridge", data=pd.DataFrame())


def _few_treated(n_treated: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    d = np.zeros(n, dtype=int)
    d[:n_treated] = 1
    x = rng.standard_normal(n)
    s = x + d + rng.standard_normal(n)
    y = x + 2.0 * d + s + rng.standard_normal(n)
    return pd.DataFrame({"y": y, "treat": d, "x1": x, "s1": s})


def test_bridge_dr_calib_counts_failed_bootstrap_draws():
    """A resample without a treated row cannot be fitted. The count in
    ``detail`` is the number of such resamples, replayed here from the
    same seed."""
    n, n_boot, seed = 40, 200, 5
    df = _few_treated(3, n)
    rng = np.random.default_rng(seed)
    lost = sum(
        df["treat"].to_numpy()[rng.integers(0, n, size=n)].sum() == 0
        for _ in range(n_boot)
    )
    assert 0 < lost < n_boot / 2
    with pytest.warns(RuntimeWarning, match=rf"{lost}/{n_boot} bootstrap replicates"):
        res = sp.bridge(
            kind="dr_calib",
            data=df,
            y="y",
            treat="treat",
            covariates=["x1"],
            n_boot=n_boot,
            seed=seed,
        )
    assert res.detail["n_boot"] == n_boot
    assert res.detail["n_boot_aipw_failed"] == lost
    assert res.detail["n_boot_calibrated_failed"] == lost
    assert sum(res.detail["boot_errors"].values()) == 2 * lost
    assert np.isfinite(res.se_a) and np.isfinite(res.se_b)


def test_bridge_dr_calib_reports_zero_failures(cross_section):
    res = sp.bridge(
        kind="dr_calib",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=20,
    )
    assert res.detail["n_boot_aipw_failed"] == 0
    assert res.detail["n_boot_calibrated_failed"] == 0
    assert res.detail["boot_errors"] == {}


def test_bridge_surrogate_refuses_when_most_draws_fail():
    """Four treated and four control rows with one surrogate and one
    covariate is the smallest sample path B accepts (four rows per arm), so
    a resample works only when it draws exactly four of each: probability
    C(8, 4) / 2**8 = 0.27."""
    df = _few_treated(4, 8)
    with pytest.raises(sp.exceptions.DataInsufficient, match="bootstrap draws failed"):
        sp.bridge(
            kind="surrogate_pci",
            data=df,
            long_term="y",
            short_term=["s1"],
            treat="treat",
            covariates=["x1"],
            n_boot=200,
        )


def test_bridge_bootstrap_does_not_swallow_programming_errors():
    from statspai.bridge.core import _bootstrap_paths

    def broken(idx):
        raise TypeError("not a failed draw")

    with pytest.raises(TypeError, match="not a failed draw"):
        _bootstrap_paths(
            {"a": broken},
            (1.0,),
            n=5,
            n_boot=3,
            rng=np.random.default_rng(0),
            label="test",
        )
