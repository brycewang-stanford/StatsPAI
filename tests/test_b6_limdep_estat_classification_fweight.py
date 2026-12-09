"""``sp.estat(..., "classification")`` after frequency weights (Chen Qiang
ch. 11, batch 6 C1).

Stata 18 MP accepts ``estat classification`` after ``[fweight=]`` and counts
each row ``w`` times (the table of the expanded data); it refuses
``pweight`` and ``iweight`` (r(101)). Reference, on the Titanic table below
(24 cells, ``freq`` = number of passengers)::

    logit survive child female class1 class2 class3 [fweight=freq]
    estat classification                 // r(ctable), r(P_corr) ...
    estat classification, cutoff(0.3)
    probit survive child female class1 class2 class3 [fweight=freq]
    estat classification
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

_ROWS = [
    (0, 0, 1, 0, 1, 0, 0, 35),
    (0, 0, 1, 0, 1, 1, 0, 17),
    (1, 0, 0, 0, 0, 0, 0, 118),
    (0, 1, 0, 0, 0, 0, 0, 154),
    (0, 0, 1, 0, 0, 0, 0, 387),
    (0, 0, 0, 1, 0, 0, 0, 670),
    (1, 0, 0, 0, 0, 1, 0, 4),
    (0, 1, 0, 0, 0, 1, 0, 13),
    (0, 0, 1, 0, 0, 1, 0, 89),
    (0, 0, 0, 1, 0, 1, 0, 3),
    (1, 0, 0, 0, 1, 0, 1, 5),
    (0, 1, 0, 0, 1, 0, 1, 11),
    (0, 0, 1, 0, 1, 0, 1, 13),
    (1, 0, 0, 0, 1, 1, 1, 1),
    (0, 1, 0, 0, 1, 1, 1, 13),
    (0, 0, 1, 0, 1, 1, 1, 14),
    (1, 0, 0, 0, 0, 0, 1, 57),
    (0, 1, 0, 0, 0, 0, 1, 14),
    (0, 0, 1, 0, 0, 0, 1, 75),
    (0, 0, 0, 1, 0, 0, 1, 192),
    (1, 0, 0, 0, 0, 1, 1, 140),
    (0, 1, 0, 0, 0, 1, 1, 80),
    (0, 0, 1, 0, 0, 1, 1, 76),
    (0, 0, 0, 1, 0, 1, 1, 20),
]
_COLS = ["class1", "class2", "class3", "class4", "child", "female", "survive", "freq"]
_F = "survive ~ child + female + class1 + class2 + class3"


def _titanic() -> pd.DataFrame:
    return pd.DataFrame(_ROWS, columns=_COLS).astype(float)


# Stata r(ctable): rows classified +, classified -, Total; columns D, ~D, Total
CUT50 = [[349, 126, 475], [362, 1364, 1726], [711, 1490, 2201]]
CUT30 = [[417, 244, 661], [294, 1246, 1540], [711, 1490, 2201]]


@pytest.mark.parametrize("estimator", [sp.logit, sp.probit])
def test_frequency_weighted_table_matches_stata(estimator):
    fit = estimator(_F, data=_titanic(), weights="freq", weights_as="frequency")
    out = sp.estat(fit, "classification")
    assert out["table"].to_numpy().tolist() == CUT50
    # r(P_corr), r(P_p1), r(P_n0), r(P_1p), r(P_0n) (percent)
    np.testing.assert_allclose(100 * out["correctly_classified"], 77.82825988187187)
    np.testing.assert_allclose(100 * out["sensitivity"], 49.08579465541491)
    np.testing.assert_allclose(100 * out["specificity"], 91.54362416107382)
    np.testing.assert_allclose(100 * out["ppv"], 73.47368421052632)
    np.testing.assert_allclose(100 * out["npv"], 79.02665121668598)


def test_frequency_weighted_cutoff_matches_stata():
    fit = sp.logit(_F, data=_titanic(), weights="freq", weights_as="frequency")
    out = sp.estat(fit, "classification", threshold=0.3)
    assert out["table"].to_numpy().tolist() == CUT30
    np.testing.assert_allclose(100 * out["correctly_classified"], 75.55656519763744)


def test_frequency_weights_equal_the_expanded_data():
    d = _titanic()
    wide = d.loc[d.index.repeat(d["freq"].astype(int))].reset_index(drop=True)
    plain = sp.estat(sp.logit(_F, data=wide), "classification")
    fw = sp.estat(
        sp.logit(_F, data=d, weights="freq", weights_as="frequency"),
        "classification",
    )
    assert fw["table"].equals(plain["table"])
    for key in ("tp", "fp", "fn", "tn"):
        assert fw[key] == plain[key]


@pytest.mark.parametrize("weights_as", ["sampling", None])
def test_sampling_and_undeclared_weights_still_refused(weights_as):
    fit = sp.logit(_F, data=_titanic(), weights="freq", weights_as=weights_as)
    with pytest.raises(MethodIncompatibility):
        sp.estat(fit, "classification")


def test_fractional_frequency_weights_refused_as_iweights():
    # declared frequency but not whole numbers: Stata's [iw=], refused
    d = _titanic().assign(fr=lambda f: f["freq"] / 3)
    fit = sp.logit(_F, data=d, weights="fr", weights_as="frequency")
    with pytest.raises(MethodIncompatibility):
        sp.estat(fit, "classification")
