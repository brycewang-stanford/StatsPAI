"""sp.topic_model against maptpx::topics on the same bytes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "topics_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "topics_R_data.csv")


@pytest.mark.parametrize(
    "case, K, prior", [("k3", 3, None), ("k2", 2, None), ("k3_shape", 3, 0.1)]
)
def test_posterior_mode(case, K, prior):
    # The posterior has several modes and the two search them differently, so
    # compare at the mode R found: start near it, with noise of 20 percent.
    ref = R[case]
    noise = np.exp(0.2 * np.random.default_rng(0).normal(size=(DATA.shape[1], K)))
    start = np.array(ref["theta"]) * noise
    fit = sp.topic_model(DATA, K, prior=prior, start=start, tol=1e-10)
    assert fit.converged
    np.testing.assert_allclose(fit.topics, ref["theta"], atol=1e-7)
    np.testing.assert_allclose(fit.weights, ref["omega"], atol=1e-7)
    # the sum of squared adjusted residuals; the two count its degrees of
    # freedom differently (see the docstring)
    row = fit.selection.iloc[0]
    np.testing.assert_allclose(
        row.dispersion * row.df, ref["dispersion"] * ref["df"], rtol=1e-5
    )
    # and the default search finds one at least as high
    own = sp.topic_model(DATA, K, prior=prior)
    assert own.log_posterior >= fit.log_posterior - 1e-6
