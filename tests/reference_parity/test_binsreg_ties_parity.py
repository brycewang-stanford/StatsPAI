"""Bin membership of ``sp.binscatter(method='binsreg')`` against Stata and R.

Five regressors on different scales, bin numbers for which edges are
observations (``700 j / J`` fractional) and for which they are midpoints.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

import statspai as sp

matplotlib.use("Agg")

FIX = Path(__file__).parent / "_fixtures"
# Parsed as text and converted by NumPy, which rounds correctly: both CSV
# parsers of pandas < 3 put some of these 17-digit numbers an ulp off (and
# differently on x86 and ARM), and an ulp moves an observation across a knot
DATA = pd.read_csv(FIX / "binsreg_ties.csv", dtype=str).astype(float)
STATA = pd.read_csv(FIX / "binsreg_ties_Stata.csv", dtype={"spec": str})
CLASSIC = pd.read_csv(FIX / "binscatter_ties_Stata.csv")
R_REF = pd.read_csv(FIX / "binsreg_ties_R.csv")


def _bins(x, n_bins=None, controls=None, ties=None):
    import matplotlib.pyplot as plt

    fig, _, out = sp.binscatter(
        DATA,
        "y",
        x,
        controls=controls,
        n_bins=n_bins,
        ci=True,
        method="binsreg",
        ties=ties,
    )
    plt.close(fig)
    return out


def _check(out, ref):
    assert out["n"].tolist() == ref["n"].astype(int).tolist()
    # Means of the same rows: rounding only.
    np.testing.assert_allclose(out["x_mean"], ref["xbar"], rtol=1e-11)
    np.testing.assert_allclose(out["y_mean"], ref["dot"], rtol=1e-11, atol=1e-13)
    # The interval fits solve ill-conditioned normal equations; the largest
    # gap seen is 3e-8 of the outcome's scale.
    np.testing.assert_allclose(out["ci_lower"], ref["lo"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(out["ci_upper"], ref["hi"], rtol=1e-6, atol=1e-7)


# The default number of bins on "coarse" (mass points) is a documented
# difference: the mass-point adjustment of the selection is not implemented.
STATA_CASES = [
    (x, s)
    for x, s in STATA[["x", "spec"]].drop_duplicates().itertuples(index=False)
    if (x, s) != ("coarse", "auto")
]


@pytest.mark.parametrize("x,spec", STATA_CASES)
def test_ties_stata_matches_stata(x, spec):
    ref = STATA[(STATA.x == x) & (STATA.spec == spec)]
    n_bins = None if spec == "auto" else int(spec.rstrip("w"))
    controls = ["w"] if spec.endswith("w") else None
    _check(_bins(x, n_bins, controls, ties="stata"), ref)


@pytest.mark.parametrize("x", ["unit", "normal", "large", "small", "coarse"])
@pytest.mark.parametrize("n_bins", [28, 33, 40, 50])
def test_default_matches_r(x, n_bins):
    ref = R_REF[(R_REF.x == x) & (R_REF.spec == n_bins)]
    _check(_bins(x, n_bins), ref)


@pytest.mark.parametrize("x", ["unit", "normal", "large", "small", "coarse"])
@pytest.mark.parametrize("n_bins", [20, 33, 40])
def test_classic_ties_stata_matches_binscatter(x, n_bins):
    import matplotlib.pyplot as plt

    ref = CLASSIC[(CLASSIC.x == x) & (CLASSIC.n_bins == n_bins)]
    fig, _, out = sp.binscatter(DATA, "y", x, n_bins=n_bins, ties="stata")
    plt.close(fig)
    assert len(out) == len(ref)
    # binscatter writes its dots with seven significant digits
    np.testing.assert_allclose(out["y_mean"], ref["ybar"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(out["x_mean"], ref["xbar"], rtol=1e-6, atol=1e-8)


def test_the_two_references_differ_here():
    """The fixture exercises the rule: R and Stata disagree on bin counts."""
    for x in ("unit", "normal", "large", "small"):
        r = R_REF[(R_REF.x == x) & (R_REF.spec == 33)].n.to_numpy()
        stata = STATA[(STATA.x == x) & (STATA.spec == "33")].n.to_numpy()
        assert np.max(np.abs(r - stata)) >= 1
