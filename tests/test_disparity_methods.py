"""Method switch and argument checks of ``sp.disparity_decompose``
(2026-12-22). The numbers of ``pocr`` and ``smi`` are checked against R
``causal.decomp`` in tests/reference_parity/test_dec22_disparity_parity.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(7)
    n = 400
    c = rng.normal(size=n)
    g = rng.integers(0, 2, n)
    m = 1.0 - 0.8 * g + 0.5 * c + rng.normal(size=n)
    y = 2.0 + 0.5 * g + m + 0.4 * g * m + 0.3 * c + rng.normal(size=n)
    return pd.DataFrame({"y": y, "g": g, "m": m, "c": c})


def _old_default(df, m_star=None):
    """The pre-1.62 estimator written out: Y ~ G + M + G M + C, mediator
    of group 1 set to the reference mean."""
    G, M, Y, C = df.g.to_numpy(float), df.m.to_numpy(), df.y.to_numpy(), df.c.to_numpy()
    X = np.column_stack([np.ones(len(df)), G, M, G * M, C])
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    m_star = M[G == 0].mean() if m_star is None else m_star
    g1 = G == 1
    cf = (b[0] + b[1] + (b[2] + b[3]) * m_star + b[4] * C[g1]).mean()
    total = Y[g1].mean() - Y[~g1].mean()
    return total, cf - Y[~g1].mean()


def test_fixed_level_reproduces_the_old_default(df):
    total, remaining = _old_default(df)
    res = sp.disparity_decompose(
        df, "y", "g", "m", covariates=["c"], method="fixed_level"
    )
    assert res.total_disparity == pytest.approx(total, abs=1e-10)
    assert res.disparity_remaining == pytest.approx(remaining, abs=1e-10)
    assert res.initial_disparity == res.disparity_remaining  # legacy name


def test_target_level_alone_still_selects_fixed_level(df):
    total, remaining = _old_default(df, m_star=0.25)
    res = sp.disparity_decompose(df, "y", "g", "m", covariates=["c"], target_level=0.25)
    assert res.method == "fixed_level" and res.target_mediator_level == 0.25
    assert res.disparity_remaining == pytest.approx(remaining, abs=1e-10)


def test_default_is_pocr_and_differs_from_fixed_level(df):
    res = sp.disparity_decompose(df, "y", "g", "m", covariates=["c"])
    assert res.method == "pocr" and res.target_mediator_level is None
    # pocr's reduction is the mediator gap times the comparison-group slope
    assert res.disparity_reduction == pytest.approx(
        res.details["mediator_gap"] * res.details["mediator_slope_comparison"],
        rel=1e-12,
    )
    old_total, _ = _old_default(df)
    assert abs(res.total_disparity - old_total) > 1e-3  # conditional vs raw


def test_smi_is_reproducible_by_seed(df):
    a = sp.disparity_decompose(
        df, "y", "g", "m", covariates=["c"], method="smi", seed=5
    )
    b = sp.disparity_decompose(
        df, "y", "g", "m", covariates=["c"], method="smi", seed=5
    )
    c = sp.disparity_decompose(
        df, "y", "g", "m", covariates=["c"], method="smi", seed=6
    )
    assert a.disparity_remaining == b.disparity_remaining
    assert a.disparity_remaining != c.disparity_remaining
    assert a.total_disparity == c.total_disparity  # the initial is deterministic


def test_without_covariates_pocr_initial_is_the_raw_gap(df):
    res = sp.disparity_decompose(df, "y", "g", "m")
    assert res.total_disparity == pytest.approx(
        df.y[df.g == 1].mean() - df.y[df.g == 0].mean(), abs=1e-12
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "bogus"},
        {"method": "pocr", "target_level": 1.0},
        {"method": "smi", "target_level": 1.0},
        {"method": "fixed_level", "intermediates": ["c"]},
    ],
)
def test_inconsistent_arguments_raise(df, kwargs):
    with pytest.raises(MethodIncompatibility):
        sp.disparity_decompose(df, "y", "g", "m", **kwargs)


def test_group_must_be_binary(df):
    bad = df.assign(g=df.g + 1)
    with pytest.raises(MethodIncompatibility, match="coded 0"):
        sp.disparity_decompose(bad, "y", "g", "m")


def test_tiny_group_raises(df):
    tiny = pd.concat([df[df.g == 0], df[df.g == 1].head(2)])
    with pytest.raises(DataInsufficient):
        sp.disparity_decompose(tiny, "y", "g", "m", covariates=["c"])


def test_dispatcher_passes_method_through(df):
    res = sp.decompose(
        "disparity", data=df, y="y", group="g", mediator="m", method="smi", seed=1
    )
    assert res.method == "smi"
