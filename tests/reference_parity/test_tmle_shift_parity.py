"""Shift interventions vs R txshift 0.4.0; densities vs glm and sl3 1.4.5."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm

import statspai as sp
from statspai.tmle._fluctuation import OutcomeScale
from statspai.tmle.shift import shift_mean

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "tmle_shift.csv")
REF = pd.read_csv(FIX / "tmle_shift_r.csv").set_index(["case", "name"])["value"]
A, W1 = DATA["A"].to_numpy(), DATA["w1"].to_numpy()
MEAN = (0.5 * DATA["w1"] + 0.3 * DATA["w2"]).to_numpy()


@pytest.mark.parametrize("fluctuation", ["standard", "weighted"])
@pytest.mark.parametrize("estimator", ["tmle", "onestep"])
@pytest.mark.parametrize("outcome", ["binary", "continuous"])
@pytest.mark.parametrize("delta", [-0.4, 0.5])
def test_given_the_nuisances(delta, outcome, estimator, fluctuation):
    """Same density and outcome regression on both sides."""

    def q(a):
        return expit(0.8 * (a - W1)) if outcome == "binary" else 0.8 * a + 0.9 * W1

    y = DATA["Y" if outcome == "binary" else "Yc"].to_numpy(dtype=float)
    n = len(y)
    # txshift bounds the density at the observed treatment by 1 / n
    g0 = np.maximum(norm.pdf(A, MEAN), 1 / n)
    psi, ic = shift_mean(
        y,
        q(A),
        q(A + delta),
        norm.pdf(A - delta, MEAN) / g0,
        g0 / norm.pdf(A + delta, MEAN),
        np.ones(n),
        estimator,
        fluctuation,
        OutcomeScale(y, 1e-5),
    )
    case = f"{outcome}_{delta}_{estimator}_{fluctuation}"
    # 1e-8: glm.fit stops its iterations at a relative deviance change of 1e-8
    assert psi == pytest.approx(REF[case, "psi"], rel=1e-8)
    assert ic.std(ddof=1) / np.sqrt(n) == pytest.approx(REF[case, "se"], rel=1e-8)


def test_pooled_hazards_equal_a_logit_on_the_long_table():
    fit = sp.conditional_density(
        DATA, "A", ["w1", "w2"], learner="linear", n_bins=6, smooth=False
    )
    np.testing.assert_allclose(fit.predict(DATA), DATA["hazard"], rtol=1e-9)


@pytest.mark.parametrize(
    "column, scale", [("location", None), ("location_scale", "linear")]
)
def test_location_scale_density(column, scale):
    """sl3 interpolates density() from 512 points; here the kernel is exact."""
    fit = sp.conditional_density(
        DATA,
        "A",
        ["w1", "w2"],
        method="location_scale",
        learner="linear",
        scale_learner=scale,
    )
    np.testing.assert_allclose(fit.predict(DATA), DATA[column], atol=1e-4)


@pytest.mark.parametrize(
    "column, scaled", [("location", False), ("location_scale", True)]
)
def test_location_scale_density_on_sl3s_grid(column, scaled):
    """The gap to sl3 is its evaluation of the kernel density: the errors are
    ours, and R's ``density()`` (512 points) interpolated at them is sl3's
    number."""
    from statspai.core._binned_kde import binned_gaussian_kde

    H = np.column_stack([np.ones(len(DATA)), DATA[["w1", "w2"]]])
    error = A - H @ np.linalg.lstsq(H, A, rcond=None)[0]
    sd = np.ones(len(A))
    if scaled:
        sd = np.sqrt(H @ np.linalg.lstsq(H, error**2, rcond=None)[0])
    error = error / sd
    points, values, _ = binned_gaussian_kde(error)
    np.testing.assert_allclose(
        np.interp(error, points, values) / sd, DATA[column], rtol=1e-9
    )
