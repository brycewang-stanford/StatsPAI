"""Designs that Stata 18 refuses with r(2000), "predicts data perfectly".

Reference: ``_fixtures/_generate_complete_separation_Stata.do``, twelve
designs for each of ``logit``, ``probit`` and ``cloglog``: a regressor of
many values, of two and of three, a factor, a square, an overlap that only a
row of weight zero makes, and four designs Stata does not refuse (one value
that holds both outcomes, two regressors that separate only together, an
overlap, and ``asis``).
"""

from __future__ import annotations

import pathlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, DataInsufficient

FIX = pathlib.Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "complete_separation.csv")
REF = pd.read_csv(FIX / "complete_separation_Stata.csv", sep=";")
CASES = [tuple(row) for row in REF.itertuples(index=False)]
SENTENCE = re.compile(r"outcome = (.+?) (>|<=) (\S+) predicts data perfectly")


def _fit(model, spec, asis, weight, **kw):
    y, *rhs = spec.split()
    if asis:
        kw["perfect_prediction"] = "keep"
    if weight:
        kw["weights"] = "w"
    return getattr(sp, model)(f"{y} ~ " + " + ".join(rhs), data=DATA, **kw)


@pytest.mark.parametrize(
    "model, spec, asis, weight, rc, sentence, nobs, ll",
    CASES,
    ids=[f"{c[0]}:{c[1]}{'|asis' * c[2]}{'|w' * c[3]}" for c in CASES],
)
def test_refused_exactly_where_stata_refuses(
    model, spec, asis, weight, rc, sentence, nobs, ll
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if rc == 2000:
            with pytest.raises(DataInsufficient) as err:
                _fit(model, spec, asis, weight)
            _, side, cut = SENTENCE.search(sentence).groups()
            _, ours, value = SENTENCE.search(str(err.value)).groups()
            assert ours == side
            # Stata prints seven digits, the message here six
            np.testing.assert_allclose(float(value), float(cut), rtol=1e-5)
            assert err.value.diagnostics["separation"] == "complete"
            return
        fit = _fit(model, spec, asis, weight)
    if rc == 1400 or float(ll) == 0:
        # Stata's logit / probit report a log likelihood of zero ("completely
        # determined"), its cloglog finds no starting values. There is no
        # maximum: the fit says so.
        assert fit.model_info["separation"] == "complete"
        assert not fit.model_info["converged"]
        np.testing.assert_allclose(fit.model_info["ll"], 0, atol=1e-6)
        return
    assert len(fit.data_info["sample_index"]) == int(nobs)
    np.testing.assert_allclose(fit.model_info["ll"], float(ll), rtol=1e-6)


def test_the_error_names_the_regressor_and_the_way_out():
    with pytest.raises(DataInsufficient, match="regressor 'x' separates") as err:
        sp.logit("y ~ z + x", data=DATA)
    assert err.value.diagnostics["regressor"] == "x"
    assert "perfect_prediction='keep'" in err.value.recovery_hint
    with pytest.warns(ConvergenceWarning, match="Complete separation"):
        kept = sp.logit("y ~ z + x", data=DATA, perfect_prediction="keep")
    assert kept.model_info["separation"] == "complete"
    # the y / x interface follows the same rule
    with pytest.raises(DataInsufficient, match="regressor 'x' separates"):
        sp.probit(y="y", x=["z", "x"], data=DATA)


def test_rows_that_left_first_are_told():
    """Level 1 predicts failure, and what remains is separated by level 2."""
    with pytest.raises(DataInsufficient, match=r"after: .*predicts failure perfectly"):
        sp.logit("y3 ~ C(three) + z", data=DATA)
