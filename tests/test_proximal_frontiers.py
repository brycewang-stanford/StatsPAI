"""Smoke tests for v0.10 Proximal Causal Inference frontier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture
def pci_data():
    rng = np.random.default_rng(42)
    n = 500
    U = rng.standard_normal(n)  # unobserved confounder
    Z = U + 0.5 * rng.standard_normal(n)  # treatment-side proxy
    W = U + 0.5 * rng.standard_normal(n)  # outcome-side proxy
    X = rng.standard_normal(n)  # observed covariate
    D = (1.0 * Z + 0.5 * X + rng.standard_normal(n) > 0).astype(int)
    Y = 2.0 * D + 1.0 * U + 0.3 * X + rng.standard_normal(n)
    return pd.DataFrame(
        {
            "y": Y,
            "treat": D,
            "z": Z,
            "w": W,
            "x": X,
        }
    )


def test_fortified_pci(pci_data):
    """Effect 2. The treatment depends on the confounder only through z, so
    the proxies are strong and one sample settles it."""
    res = sp.fortified_pci(
        pci_data,
        y="y",
        treat="treat",
        proxy_z=["z"],
        proxy_w=["w"],
        covariates=["x"],
    )
    assert "Fortified" in res.method
    assert abs(res.estimate - 2.0) < 4 * res.se
    assert list(res.detail["estimator"]) == ["fPMR", "fPOR", "fPIPW"]


def test_bidirectional_pci_needs_an_interaction_instrument(pci_data):
    """Without covariates there is nothing to interact the proxy with."""
    with pytest.raises(sp.exceptions.IdentificationFailure, match="covariate"):
        sp.bidirectional_pci(
            pci_data,
            y="y",
            treat="treat",
            proxy_z=["z"],
            proxy_w=["w"],
            nonlinear="interaction",
        )


def test_bidirectional_pci_warns_when_everything_is_linear(pci_data):
    """The proxies and the covariate are jointly normal, so E(W | Z, X) is
    linear and the product has no explanatory power. The treatment is binary,
    which a pair of linear equations with feedback does not allow either."""
    with pytest.warns(sp.exceptions.AssumptionWarning) as record:
        sp.bidirectional_pci(
            pci_data,
            y="y",
            treat="treat",
            proxy_z=["z"],
            proxy_w=["w"],
            covariates=["x"],
        )
    said = " ".join(str(w.message) for w in record)
    assert "first-stage F" in said and "looks linear" in said
    assert "'treat' has two values" in said


def test_bidirectional_pci_takes_one_proxy_per_side(pci_data):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="one proxy_z"):
        sp.bidirectional_pci(
            pci_data, y="y", treat="treat", proxy_z=["z", "x"], proxy_w=["w"]
        )


def test_pci_mtp(pci_data):
    df = pci_data.copy()
    df["treat"] = pd.qcut(df["y"], q=4, labels=False).astype(float)  # continuous
    res = sp.pci_mtp(
        df,
        y="y",
        treat="treat",
        proxy_z=["z"],
        proxy_w=["w"],
        delta=1.0,
        covariates=["x"],
        n_boot=50,
    )
    assert hasattr(res, "estimate")
    assert res.model_info["delta"] == 1.0


def test_select_pci_proxies(pci_data):
    df = pci_data.copy()
    df["noise1"] = np.random.default_rng(1).standard_normal(len(df))
    df["noise2"] = np.random.default_rng(2).standard_normal(len(df))
    res = sp.select_pci_proxies(
        df,
        y="y",
        treat="treat",
        candidates=["z", "w", "noise1", "noise2"],
        covariates=["x"],
        top_k=2,
    )
    assert isinstance(res, sp.ProxyScoreResult)
    assert len(res.recommended_z) <= 2
    assert len(res.recommended_w) <= 2
    # The "good" proxies (z, w) should outscore pure noise
    z_top = res.z_candidates.iloc[0]["name"]
    w_top = res.w_candidates.iloc[0]["name"]
    assert z_top in {"z", "w"}
    assert w_top in {"z", "w"}
