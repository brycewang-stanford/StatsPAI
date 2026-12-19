"""``sp.mhbounds`` against Stata ``rmhbounds`` (Litwok; SSC, 2020-07-04).

Data: ``_fixtures/mhbounds_data.csv`` (a stratified sample of 400, with the
columns the options read) and ``_fixtures/mhbounds_pairs.csv`` (120 matched
pairs), written by ``_generate_mhbounds_data.py``; every column is an
integer, so both sides read the same values. Reference:
``_fixtures/mhbounds_Stata.txt``, the matrix ``outmat`` that ``rmhbounds``
leaves behind, written by ``_generate_mhbounds_Stata.do`` at 17 digits
(Stata 18 MP).

The statistics are closed-form sums of exact noncentral-hypergeometric
moments, so the two programs agree to about 1e-14; the tolerance 1e-10 is
far below any reportable digit. Stata forms the p-value as ``1 - normal(Q)``,
which carries an absolute error of about 1e-16: the p-values are compared
at 1e-10 relative with an absolute floor of 1e-15 (the smallest, 3e-13,
therefore to three digits; its Q is compared at 1e-10).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
GAMMAS = [1.25, 1.5, 2.0, 3.0]

# case -> (file, outcome, strata, weights, support)
CASES = {
    "strata": ("mhbounds_data.csv", "y", "s", "one", "sup"),
    "strata_w": ("mhbounds_data.csv", "y", "s", "w", "sup"),
    "pooled": ("mhbounds_data.csv", "y", None, "one", "sup"),
    "strata_sup2": ("mhbounds_data.csv", "y", "s", "one", "sup2"),
    "strata_w2": ("mhbounds_data.csv", "y", "s", "w2", "sup"),
    "strata_yy": ("mhbounds_data.csv", "yy", "s", "one", "sup"),
    "pairs": ("mhbounds_pairs.csv", "y", "pair", None, None),
}


@pytest.fixture(scope="module")
def stata():
    out: dict = {}
    text = (FIX / "mhbounds_Stata.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name, *nums = line.split()
        out.setdefault(name, []).append([float(v) for v in nums])
    return {k: np.array(v) for k, v in out.items()}


def _run(case):
    file, y, strata, weights, support = CASES[case]
    data = pd.read_csv(FIX / file)
    with warnings.catch_warnings():
        # non-0/1 weights and dropped missing outcomes warn by design
        warnings.simplefilter("ignore", UserWarning)
        return sp.mhbounds(
            data, y, "d", strata, gamma=GAMMAS, weights=weights, support=support
        ).detail


@pytest.mark.parametrize("case", sorted(CASES))
def test_mhbounds_matches_rmhbounds(stata, case) -> None:
    ref = stata[case]
    det = _run(case)
    # Gamma = 1 is always the first row on both sides
    np.testing.assert_allclose(det["Gamma"], ref[:, 0], rtol=0, atol=0)
    np.testing.assert_allclose(det["Q_mh_plus"], ref[:, 1], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(det["Q_mh_minus"], ref[:, 2], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(det["p_mh_plus"], ref[:, 3], rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(det["p_mh_minus"], ref[:, 4], rtol=1e-10, atol=1e-15)


def test_unit_weights_and_control_weights_agree(stata) -> None:
    # rmhbounds reads weight() only to tell matched rows from unmatched ones
    np.testing.assert_allclose(stata["strata"], stata["strata_w"], rtol=1e-14)
    pd.testing.assert_frame_equal(_run("strata"), _run("strata_w"))
