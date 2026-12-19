"""``sp.ps_blocks`` against Stata ``psreg`` (SSC; Bazzoli, De Poli and
Piazzalunga), the blocking algorithm of Imbens (2015).

``psreg re78 treat <covariates>, [logit] ate`` estimates a propensity score,
chooses the blocks by repeated median splits and stores them in
``_blockgroup``. ``_generate_ps_blocks_Stata.do`` ran it (Stata 18) on
``_fixtures/ps_select_data.csv`` for six propensity models (four logit, two
probit; three to ten covariates, two of them with heavily tied scores) and
wrote ``ps_blocks_Stata.csv``: the block of each of the 614 units and the
score of each model (``predict double``).

What is compared: the block label of **every unit**, for all six models,
from the same scores. They are identical under ``pooled=True,
n_min_treated=1, n_min_control=1``.

Convention, located from psreg's output (its source was not read):
psreg's rule is not the one printed in Imbens (2015; read in the working
paper version, IZA DP 8049, section 5.3), which ``sp.ps_blocks`` follows by
default. psreg tests with the pooled-variance t-statistic where the paper's
formula is the unequal-variance one, and it splits whenever each half keeps
one treated unit where the paper sets a minimum per arm (``sp.ps_blocks``:
three). Under the default rule ``sp.ps_blocks`` reproduces three of the six
partitions (cases 3, 5, 6); case 4 differs only through the minimum per arm
(tested below); cases 1 and 2 differ through the variance. The psreg blocks
are the same whether the score or its log-odds is tested, so that choice is
not pinned here.

Not compared: psreg's default (ATT) splits at the median of the treated
units, which ``sp.ps_blocks`` does not offer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FX / "ps_select_data.csv")
REF = pd.read_csv(FX / "ps_blocks_Stata.csv")
CASES = [1, 2, 3, 4, 5, 6]
PSREG = dict(pooled=True, n_min_treated=1, n_min_control=1)


def _blocks(case: int, **kwargs) -> np.ndarray:
    res = sp.ps_blocks(DATA, "treat", REF[f"ps{case}"].to_numpy(), **kwargs)
    return res.blocks.to_numpy() + 1  # psreg numbers its blocks from 1


def test_fixture_rows_are_the_data_rows():
    assert REF["row"].tolist() == list(range(1, len(DATA) + 1))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("linearize", [True, False])
def test_every_unit_is_in_psregs_block(case, linearize):
    got = _blocks(case, linearize=linearize, **PSREG)
    np.testing.assert_array_equal(got, REF[f"block{case}"].to_numpy())


@pytest.mark.parametrize("case", CASES)
def test_block_table_counts_equal_psregs_tabulation(case):
    res = sp.ps_blocks(DATA, "treat", REF[f"ps{case}"].to_numpy(), **PSREG)
    tab = pd.crosstab(REF[f"block{case}"], DATA["treat"])
    assert res.table["n_control"].tolist() == tab[0].tolist()
    assert res.table["n_treated"].tolist() == tab[1].tolist()
    assert res.n_blocks == tab.shape[0]
    assert res.model_info["pooled"] is True


def test_default_rule_reproduces_psreg_where_the_conventions_do_not_bind():
    """Unequal-variance t and three units per arm (the papers' rule) give
    psreg's partition in cases 3, 5 and 6."""
    for case in (3, 5, 6):
        np.testing.assert_array_equal(_blocks(case), REF[f"block{case}"].to_numpy())


def test_case_4_differs_only_by_the_three_treated_minimum():
    """psreg splits the lowest block into halves of which one has two
    treated units; the default rule refuses, n_min_treated=2 accepts."""
    ref = REF["block4"].to_numpy()
    tab = pd.crosstab(ref, DATA["treat"])
    assert tab.loc[1, 1] == 2
    np.testing.assert_array_equal(_blocks(4, n_min_treated=2), ref)
    merged = np.where(ref == 1, 1, ref - 1)  # psreg's blocks 1 and 2 as one
    np.testing.assert_array_equal(_blocks(4), merged)


def test_pooled_t_statistic_is_the_equal_variance_two_sample_t():
    """Identity: the reported pooled statistic is the classical two-sample
    t (scipy), block by block."""
    from scipy import stats

    score = REF["ps1"].to_numpy()
    res = sp.ps_blocks(DATA, "treat", score, linearize=False, **PSREG)
    w = DATA["treat"].to_numpy()
    for j, row in res.table.iterrows():
        m = res.blocks.to_numpy() == j
        want = stats.ttest_ind(score[m & (w == 1)], score[m & (w == 0)]).statistic
        assert row["t_stat"] == pytest.approx(want, rel=1e-10)
