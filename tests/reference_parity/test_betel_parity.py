"""The likelihood of ``sp.betel`` against R momentfit 1.0 and gmm 1.9-1."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.mcmc.tilted_likelihood import tilt

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "betel_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fit(ref):
    return sp.betel(
        "y ~ x + (d ~ z1 + z2)",
        pd.DataFrame(ref["data"]),
        prior_var=1e10,
        draws=200,
        burnin=200,
        seed=1,
    )


def test_flat_prior_mode_is_the_etel_estimator(ref, fit):
    # both optimisers stop at about 1e-7 of a standard error
    assert fit.mode.to_numpy() == pytest.approx(
        np.array(ref["theta_momentfit"]), rel=1e-6
    )
    assert fit.mode.to_numpy() == pytest.approx(np.array(ref["theta_gmm"]), rel=1e-6)


def test_log_likelihood_and_tilting_vector(ref, fit):
    assert fit.log_likelihood_at_mode == pytest.approx(
        ref["at_estimate"]["loglik"], rel=1e-10
    )
    G = fit._parts["moments"](np.array(ref["other_theta"]))
    val, lam = tilt(G)
    assert val == pytest.approx(ref["at_other"]["loglik"], rel=1e-10)
    assert lam == pytest.approx(np.array(ref["at_other"]["lambda"]), abs=1e-8)


def test_implied_probabilities(ref, fit):
    assert fit.probabilities() == pytest.approx(
        np.array(ref["probabilities_momentfit"]), abs=1e-7
    )
