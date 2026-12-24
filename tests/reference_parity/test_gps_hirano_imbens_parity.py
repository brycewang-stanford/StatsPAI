"""``sp.gpscore`` and ``sp.dose_response(method='hirano_imbens')`` against
Stata ``gpscore`` / ``doseresponse`` (Bia and Mattei, st0150_4) on the same
file; ``_fixtures/_generate_gps_hirano_imbens_Stata.do`` runs them as black
boxes."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = ["x1", "x2", "x3"]
CURVES = {
    "quad": dict(transform="log"),
    "linear": dict(treat_degree=1, gps_degree=1),
    "nointer": dict(transform="log", treat_degree=3, gps_degree=1, interaction=False),
    "logit": dict(transform="log", gps_degree=1, outcome_type="logit"),
}


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "gps_hirano_imbens_data.csv")


@pytest.mark.parametrize(
    "transform, name, tol",
    [
        # Stata's ml stops at 4e-9 of sigma, which the tails of the normal
        # density magnify (observed 6e-7)
        ("log", "ln", 1e-6),
        ("boxcox", "boxcox", 1e-6),
        # the zero-skewness commands stop at a skewness of 3e-5 and 3e-4;
        # the root here is exact (observed 1.1e-4 and 1.7e-3 in the tails;
        # 5e-7 against the commands run to convergence, next test)
        ("bcskew0", "bcskew0", 2e-4),
        ("lnskew0", "lnskew0", 2e-3),
    ],
)
def test_scores(df, transform, name, tol):
    ref = pd.read_csv(FIX / "gps_hirano_imbens_scores.csv")
    res = sp.gpscore(df, "t", X, transform=transform, cutpoints=[1, 2, 3], gps_blocks=4)
    assert res.sigma == pytest.approx(ref[f"s_{name}"][0], rel=min(tol, 2e-4))
    assert np.asarray(res.gps) == pytest.approx(ref[f"r_{name}"].to_numpy(), rel=tol)


@pytest.mark.parametrize("transform, tag", [("bcskew0", "bc"), ("lnskew0", "ln")])
def test_zero_skewness_scores_when_stata_converges(df, transform, tag):
    """The whole gap of the two rows above is lnskew0 / bcskew0 stopping at
    |skewness| < 0.001. Passing gpscore the treatment those commands produce
    by default reproduces the stock scores; with ``zero(1e-11)`` the scores
    and sigma are StatsPAI's
    (``_fixtures/_generate_gps_skew0_tight_Stata.do``)."""
    rerun = pd.read_csv(FIX / "gps_skew0_tight_scores.csv")
    stock = pd.read_csv(FIX / "gps_hirano_imbens_scores.csv")
    np.testing.assert_allclose(
        rerun[f"r_{tag}_default"], stock[f"r_{transform}"], rtol=1e-12
    )
    res = sp.gpscore(df, "t", X, transform=transform, cutpoints=[1, 2, 3], gps_blocks=4)
    assert res.sigma == pytest.approx(rerun[f"s_{tag}_tight"][0], rel=1e-7)
    np.testing.assert_allclose(np.asarray(res.gps), rerun[f"r_{tag}_tight"], rtol=1e-6)


def _balance_tables():
    text = (FIX / "gps_hirano_imbens_balance.txt").read_text(encoding="utf-8")
    number = r"(-?[\d.]+)\s+([\d.]+)\s+(-?[\d.]+)"
    for part in text.split("Q=")[1:]:
        yield part.split("\n")[0], np.array(
            [list(map(float, m)) for m in re.findall(r"x[123]\s+" + number, part)]
        )


@pytest.mark.parametrize("label, stata", list(_balance_tables()))
def test_balance_tests(df, label, stata):
    q, index = (3, "mean") if label == "mean" else (int(label), "median")
    res = sp.gpscore(
        df, "t", X, transform="log", cutpoints=[1, 2, 3], gps_blocks=q, index=index
    )
    ours = res.balance[["difference", "std_error", "t"]].to_numpy()
    assert ours.shape == stata.shape == (12, 3)
    # Stata prints the differences and errors with five decimals and the
    # t statistics with five significant digits, at most five decimals. Half
    # a unit of the last printed digit, plus 1% for ties.
    assert np.max(np.abs(ours[:, :2] - stata[:, :2])) <= 5.05e-6
    size = np.floor(np.log10(np.abs(ours[:, 2])))
    unit = 10.0 ** np.maximum(size - 4, -5)
    assert np.all(np.abs(ours[:, 2] - stata[:, 2]) <= 0.505 * unit)


@pytest.mark.parametrize("spec", list(CURVES))
def test_curves(df, spec):
    ref = pd.read_csv(FIX / "gps_hirano_imbens_curves.csv").query("spec == @spec")
    y = "yb" if spec == "logit" else "y"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = sp.dose_response(
            df,
            y,
            "t",
            X,
            method="hirano_imbens",
            doses=ref.treatment_level.tolist(),
            delta=1,
            n_bootstrap=0,
            **CURVES[spec],
        )
    # the ado stores the curve in single precision (6e-8 relative)
    assert res.detail["response"].to_numpy() == pytest.approx(
        ref.dr.to_numpy(), rel=2e-7
    )
    # the effect is a difference of two such numbers: its error is at most
    # one single-precision spacing of the larger of them
    gap = np.abs(res.detail["delta_effect"].to_numpy() - ref.diff_dr.to_numpy())
    larger = np.maximum(ref.dr.abs(), (ref.dr + ref.diff_dr).abs())
    assert np.all(gap <= np.spacing(larger.to_numpy(dtype=np.float32)) * 1.01)
