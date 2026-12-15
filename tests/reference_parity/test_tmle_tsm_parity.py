"""``sp.tmle(estimand='TSM')`` against R ``tmle`` 2.1.1, level by level.

R takes a binary treatment, so ``_fixtures/_generate_tmle_tsm.R`` calls it
once per level with ``A = 1{a == level}`` and the same initial fits (stored
to 12 digits in ``tmle_tsm.csv``, synthetic data). Only the targeting step
and the influence function are then at work.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.mark.parametrize("outcome, q", [("y", "q"), ("yb", "qb")])
def test_means_and_standard_errors(outcome, q):
    df = pd.read_csv(FIX / "tmle_tsm.csv")
    ref = pd.read_csv(FIX / "tmle_tsm_r.csv")
    ref = ref[ref["outcome"] == outcome]
    r = sp.tmle(
        df,
        outcome,
        "a",
        ["x1", "x2"],
        estimand="TSM",
        Q=df[[f"{q}{k}" for k in range(3)]].to_numpy(),
        g1W=df[["g0", "g1", "g2"]].to_numpy(),
        q_bound=5e-4,  # tmle's alpha = 0.9995
    )
    t = r.detail.iloc[:3]
    # tmle fits the fluctuation by glm: its deviance rule leaves about 1e-9
    assert np.allclose(t["estimate"], ref["estimate"], rtol=1e-8, atol=0)
    assert np.allclose(t["se"], ref["se"], rtol=1e-8, atol=0)
