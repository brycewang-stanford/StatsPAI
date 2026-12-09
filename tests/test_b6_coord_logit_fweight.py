"""Frequency-weighted logit / probit: classification statistics and the
grouped Hosmer-Lemeshow test count every row ``freq`` times.

Data: Titanic (Chen Qiang 2e ch. 11), 24 covariate cells with counts.
Stata 18 MP::

    logit survive child female class1 class2 class3 [fweight=freq]
    estat classification            // 349 126 / 362 1364, 77.8283%
    estat classification, cutoff(.3) // 417 244 / 294 1246, 75.5566%
    estat gof, group(10)            // chi2(4) = 36.1857136926734, 6 groups
    lroc                            // .759725864044616

(probit gives the same classification table.)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

DATA = Path(__file__).parent / "reference_parity" / "_fixtures" / "b6_titanic_freq.csv"
FORMULA = "survive ~ child + female + class1 + class2 + class3"


def _fit(fn=sp.logit, **kw):
    return fn(FORMULA, data=pd.read_csv(DATA), weights="freq", **kw)


@pytest.mark.parametrize("fn", [sp.logit, sp.probit])
def test_classification_counts_frequency_weights_as_stata(fn):
    m = _fit(fn, weights_as="frequency")
    cls = m.model_info["classification"]
    assert (cls["tp"], cls["fp"], cls["fn"], cls["tn"]) == (349, 126, 362, 1364)
    assert m.model_info["pcp"] == pytest.approx(77.82825988187187, rel=1e-12)
    at3 = m.classification_table(cutoff=0.3)
    assert (at3["tp"], at3["fp"], at3["fn"], at3["tn"]) == (417, 244, 294, 1246)
    assert at3["pcp"] == pytest.approx(100 * 1663 / 2201, rel=1e-12)


def test_classification_equals_the_expanded_data():
    d = pd.read_csv(DATA)
    expanded = d.loc[d.index.repeat(d["freq"])].reset_index(drop=True)
    plain = sp.logit(FORMULA, data=expanded)
    weighted = _fit(weights_as="frequency")
    for key in ("tp", "fp", "fn", "tn"):
        assert weighted.model_info["classification"][key] == (
            plain.model_info["classification"][key]
        )
    assert weighted.model_info["hosmer_lemeshow"]["chi2"] == pytest.approx(
        plain.model_info["hosmer_lemeshow"]["chi2"], rel=1e-9
    )
    # the fit's own Hosmer-Lemeshow is Stata's estat gof, group(10)
    assert weighted.model_info["hosmer_lemeshow"]["chi2"] == pytest.approx(
        36.1857136926734, rel=1e-7
    )


def test_grouped_gof_after_frequency_weights_matches_stata():
    out = sp.logit_gof(_fit(weights_as="frequency"), groups=10)
    assert out["n"] == 2201 and out["n_groups"] == 6 and out["df"] == 4
    # coefficients agree with Stata to ~1e-9 (stopping rule), hence rel 1e-7
    assert out["statistic"] == pytest.approx(36.1857136926734, rel=1e-7)


def test_grouped_gof_still_refused_for_unlabelled_weights():
    with pytest.raises(sp.MethodIncompatibility):
        sp.logit_gof(_fit(), groups=10)
    assert np.isfinite(sp.logit_gof(_fit())["statistic"])
