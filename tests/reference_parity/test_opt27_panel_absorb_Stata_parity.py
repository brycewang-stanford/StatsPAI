"""Which regressor ``sp.absorb_ols(collinear_tol=)`` omits, against ``reghdfe``.

Reference: SSC reghdfe 6.13.1, ``tolerance()`` from 1e-4 to 1e-10
(``_fixtures/_generate_opt27_panel_absorb.do``). A regressor goes when its sum of
squares within the fixed effects is at most ``min(1e-6, tol / 10)`` of its total.

The wild cluster bootstrap with Mammen weights, against SSC boottest and against
its exact distribution (``_fixtures/_generate_opt27_panel_mammen.do``).
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FX / "opt27_panel_absorb_Stata.csv", skipinitialspace=True)


@pytest.fixture(scope="module")
def d():
    d = pd.read_csv(FX / "opt27_panel_absorb.csv")
    d = d[d.y.notna() & d.x1.notna() & ~d.firm.isin([998, 999])].copy()
    # reghdfe measures the total around zero, we around the mean: the same
    # number for a regressor with mean zero, as here
    d["g0"] -= d.g0.mean()
    d["e"] -= d.e.mean()
    return d


@pytest.mark.parametrize("row", range(len(REF)))
def test_collinearity_screen(d, row):
    ref = REF.iloc[row]
    fit = sp.absorb_ols(
        d.y.to_numpy(),
        np.column_stack([d.x1, d.g0 + ref["scale"] * d.e]),
        d[["firm", "year"]],
        tol=1e-12,
        collinear_tol=ref["tol"],
    )
    assert fit["omitted"] == ([1] if ref["b_q"] == 0 else [])
    # reghdfe's sweep at 1e-4 leaves the coefficient 1e-13 away
    np.testing.assert_allclose(fit["coef"][0], ref["b_x1"], rtol=1e-9)
    if ref["b_q"] != 0:
        # a regressor that is 1 - 1e-7 firm effect amplifies its rounding 1e3 times
        np.testing.assert_allclose(fit["coef"][1], ref["b_q"], rtol=1e-9)


def _exact_mammen_p(d, j):
    """p-value over all 2^6 draws, each with its Mammen probability.

    Null imposed, dummies for the firms, statistic studentised by the
    clustered variance: written out, no package code. A draw that multiplies all
    residuals by one number gives the observed statistic again (probability
    0.144 here); it does not count as larger, whatever its last digit.
    """
    firms = pd.get_dummies(d.firm).to_numpy(float)
    within = np.eye(len(d)) - firms @ np.linalg.pinv(firms)
    y, x = within @ d.y.to_numpy(), within @ d[["x1", "x2"]].to_numpy()
    g = pd.factorize(d.region)[0]
    bread = np.linalg.inv(x.T @ x)

    def t(outcome):
        b = bread @ x.T @ outcome
        e = outcome - x @ b
        score = np.array([x[g == c].T @ e[g == c] for c in range(g.max() + 1)])
        return abs(b[j]) / np.sqrt((bread @ score.T @ score @ bread)[j, j])

    other = x[:, 1 - j]
    fitted = other * (other @ y / (other @ other))
    root = np.sqrt(5)
    value = np.array([(1 - root) / 2, (1 + root) / 2])
    share = np.array([(root + 1) / (2 * root), (root - 1) / (2 * root)])
    observed, p = t(y), 0.0
    for draw in itertools.product((0, 1), repeat=g.max() + 1):
        draw = np.array(draw)
        star = fitted + (y - fitted) * value[draw][g]
        p += share[draw].prod() * (t(star) > observed * (1 + 1e-10))
    return p


@pytest.mark.parametrize("j, term", [(0, "x1"), (1, "x2")])
def test_mammen_weights(j, term):
    """Only the draws are random: ours and Stata's meet the exact p-value."""
    d = pd.read_csv(FX / "opt27_panel_absorb.csv").dropna(subset=["y", "x1", "x2"])
    d = d[~d.firm.isin([998, 999])]
    ref = pd.read_csv(FX / "opt27_panel_mammen_Stata.csv", skipinitialspace=True)
    ref = ref[ref["term"] == term]
    fit = sp.hdfe_ols(
        "y ~ x1 + x2 | firm",
        d,
        cluster="region",
        wild=True,
        wild_weight_type="mammen",
        wild_n_boot=99_999,
        wild_seed=1,
        tol=1e-12,
    )
    np.testing.assert_allclose(fit.tvalues[term], ref["t"], rtol=1e-9)
    p = _exact_mammen_p(d, j)
    noise = 4 * np.sqrt(p * (1 - p) / 99_999)
    assert abs(fit.cluster_info["wild_p"][term] - p) < noise
    assert (abs(ref["p"] - p) < noise).all()
