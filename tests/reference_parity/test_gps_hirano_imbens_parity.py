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
        ("log", "ln", 2e-6),
        ("boxcox", "boxcox", 2e-6),
        # the zero-skewness commands stop at a skewness of 3e-5 and 3e-4;
        # the root here is exact (observed 1.1e-4 and 1.7e-3 in the tails)
        ("bcskew0", "bcskew0", 2e-4),
        ("lnskew0", "lnskew0", 2e-3),
    ],
)
def test_scores(df, transform, name, tol):
    ref = pd.read_csv(FIX / "gps_hirano_imbens_scores.csv")
    res = sp.gpscore(df, "t", X, transform=transform, cutpoints=[1, 2, 3], gps_blocks=4)
    assert res.sigma == pytest.approx(ref[f"s_{name}"][0], rel=min(tol, 2e-4))
    assert np.asarray(res.gps) == pytest.approx(ref[f"r_{name}"].to_numpy(), rel=tol)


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
    # t statistics with five significant digits
    assert ours[:, :2] == pytest.approx(stata[:, :2], abs=6e-6)
    assert ours[:, 2] == pytest.approx(stata[:, 2], abs=6e-5)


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
    assert res.detail["delta_effect"].to_numpy() == pytest.approx(
        ref.diff_dr.to_numpy(), abs=5e-7
    )
