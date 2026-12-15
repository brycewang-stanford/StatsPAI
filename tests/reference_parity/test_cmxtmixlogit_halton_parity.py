"""``sp.mixlogit`` on the draws of Stata's ``cmxtmixlogit, intmethod(halton)``.

Stata's default integration sequence (Hammersley) is not offered here; with
``intmethod(halton) intpoints(R) intburn(b)`` both programs maximise the same
simulated likelihood. Reference: Stata 18 MP,
``_generate_cmxtmixlogit_stata.do``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).resolve().parent / "_fixtures"
REF = pd.read_csv(FIX / "cmxtmixlogit_stata.csv", skipinitialspace=True)


@pytest.mark.parametrize("i", range(len(REF)))
def test_same_simulated_maximum(i):
    ref = REF.iloc[i]
    fit = sp.mixlogit(
        pd.read_csv(FIX / "cmxtmixlogit_data.csv"),
        y="choice",
        chid="chid",
        alt="alt",
        x_fixed=["price"],
        x_random=["qual", "speed"],
        panel_id="id",
        n_draws=50,
        halton_burn=int(ref.intburn),
        halton_shift=False,
        robust=False,
    )
    # the same function of the same draws: the maximum agrees to rounding
    np.testing.assert_allclose(
        fit.diagnostics["log_likelihood"], ref.ll, rtol=1e-11, atol=0
    )
    # the maximiser: Stata stops on a relative change of 1e-10
    ours = fit.params[["price", "mean_qual", "mean_speed"]].to_numpy()
    np.testing.assert_allclose(ours, ref[["price", "qual", "speed"]], rtol=2e-6)
    np.testing.assert_allclose(
        np.abs(fit.params[["sd_qual", "sd_speed"]].to_numpy()),
        ref[["sd_qual", "sd_speed"]],
        rtol=2e-6,
    )
    se = fit.std_errors[["price", "mean_qual"]].to_numpy()
    np.testing.assert_allclose(se, ref[["se_price", "se_qual"]], rtol=1e-4)
