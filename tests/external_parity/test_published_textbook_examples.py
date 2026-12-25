"""Six worked examples that are short enough to type in.

Survival, pooled studies, stratified tables and the false discovery rate, each
on the data of a well-known paper or book, against numbers that somebody else
printed. Nothing here was produced by StatsPAI. A value agrees when it rounds
to the one in print, and every call uses the defaults.

The sources are in ``PUBLISHED_REFERENCE_VALUES.md``. The conventions that would
give other numbers on the same data are in the answer keys of
https://github.com/JuanTorres29/answer-key (CC0), where these examples come from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

# Weeks in remission of 42 children with leukaemia (Freireich et al., 1963), the
# trial of Cox (1972). A plus sign marks those who were still in remission.
SIX_MP = (
    "6 6 6 6+ 7 9+ 10 10+ 11+ 13 16 17+ 19+ 20+ 22 23 25+ 32+ 32+ 34+ 35+"
).split()
PLACEBO = "1 1 2 2 3 4 4 5 5 8 8 8 8 11 11 12 12 15 17 22 23".split()

# Borenstein et al. (2009), Introduction to Meta-Analysis, chapter 14.
EFFECTS = [0.09452437, 0.27735640, 0.36654635, 0.66438510, 0.46180798, 0.18516464]
VARIANCES = [0.03294729, 0.03070488, 0.04987975, 0.01051408, 0.04266460, 0.02342033]

# Admissions to Berkeley in 1973 (Bickel et al., 1975), a table per department:
# admitted and rejected in rows, men and women in columns.
BERKELEY = [
    [[512, 89], [313, 19]],
    [[353, 17], [207, 8]],
    [[120, 202], [205, 391]],
    [[138, 131], [279, 244]],
    [[53, 94], [138, 299]],
    [[22, 24], [351, 317]],
]

# Benjamini and Hochberg (1995), section 3.2.
FIFTEEN_P = [
    0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240,
    0.4262, 0.5719, 0.6528, 0.7590, 1.0000,
]  # fmt: skip


def rounds_to(value: float, printed: str) -> bool:
    """Whether ``value`` rounds to a number as it was printed."""
    decimals = len(printed.partition(".")[2])
    return abs(value - float(printed)) <= 0.5 * 10.0**-decimals + 1e-12


@pytest.fixture(scope="module")
def remission() -> pd.DataFrame:
    weeks = SIX_MP + PLACEBO
    return pd.DataFrame(
        {
            "weeks": [float(one.rstrip("+")) for one in weeks],
            "relapse": [int(not one.endswith("+")) for one in weeks],
            "six_mp": [1] * len(SIX_MP) + [0] * len(PLACEBO),
        }
    )


def test_kaplan_meier_with_greenwood_errors(remission):
    fit = sp.kaplan_meier(remission[remission.six_mp == 1], "weeks", "relapse")
    at = fit.survival_table[fit.survival_table["n_event"] > 0]
    printed = {
        6: ("0.8571", "0.0764"),
        7: ("0.8067", "0.0869"),
        10: ("0.7529", "0.0963"),
        13: ("0.6902", "0.1068"),
        16: ("0.6275", "0.1141"),
        22: ("0.5378", "0.1282"),
        23: ("0.4482", "0.1346"),
    }
    assert at["time"].tolist() == list(printed)
    for row, (survival, std_err) in zip(at.itertuples(), printed.values()):
        assert rounds_to(row.survival, survival)
        assert rounds_to(row.std_err, std_err)


def test_logrank(remission):
    result = sp.logrank_test(remission, "weeks", "relapse", "six_mp")
    assert rounds_to(result["test_statistic"], "16.7929")
    assert rounds_to(result["p_value"], "0.0000417")


def test_cox_handles_ties_as_efron(remission):
    """Breslow's way gives -1.509, and the two exact ones -1.598 and -1.628."""
    fit = sp.cox(
        data=remission, duration="weeks", event="relapse", x=["six_mp"],
        hazard_ratio=False,
    )  # fmt: skip
    assert rounds_to(float(fit.params.iloc[0]), "-1.572125")
    assert rounds_to(float(fit.std_errors.iloc[0]), "0.4124")


def test_dersimonian_laird():
    """Restricted maximum likelihood gives 0.3604, and Paule and Mandel 0.3660."""
    fit = sp.meta_analysis(EFFECTS, np.sqrt(VARIANCES))
    assert rounds_to(fit.random_estimate, "0.3582")
    assert rounds_to(fit.random_se, "0.1052")
    assert rounds_to(fit.tau2, "0.0373")
    assert rounds_to(fit.q, "12.0033")
    assert rounds_to(100 * fit.i2, "58.34")


def test_dersimonian_laird_never_goes_below_zero():
    """Studies that agree more than chance allows have no variance between them."""
    fit = sp.meta_analysis([0.3, 0.3, 0.3, 0.3], np.sqrt([0.01, 0.02, 0.03, 0.04]))
    assert fit.tau2 == 0
    assert fit.random_se == pytest.approx(np.sum([100, 50, 100 / 3, 25]) ** -0.5)


def test_mantel_haenszel_with_the_error_of_robins_breslow_and_greenland():
    fit = sp.mantel_haenszel([np.array(table, dtype=float) for table in BERKELEY])
    assert rounds_to(fit.estimate, "0.9046968")
    assert rounds_to(fit.ci[0], "0.7719074")
    assert rounds_to(fit.ci[1], "1.0603298")


def test_benjamini_hochberg_rejects_four():
    adjusted = sp.benjamini_hochberg(FIFTEEN_P)
    assert np.flatnonzero(adjusted <= 0.05).tolist() == [0, 1, 2, 3]
