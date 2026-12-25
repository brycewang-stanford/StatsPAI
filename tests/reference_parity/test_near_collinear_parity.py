"""``sp.regress`` on nearly collinear columns against R ``lm`` and Stata.

Two columns correlated above ``1 - 1e-8`` were taken for duplicates: the
default omitted one and ``collinear='stata'`` raised, on designs both
programs estimate. ``'omit'`` now omits the second column where R's ``lm``
does, ``'stata'`` where Stata's ``regress`` does.

Data, R and Stata scripts: ``_fixtures/_generate_near_collinear_*``.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(HERE / "near_collinear.csv", float_precision="round_trip")
R = json.loads((HERE / "near_collinear_R.json").read_text(encoding="utf-8"))
STATA = json.loads((HERE / "near_collinear_Stata.json").read_text(encoding="utf-8"))
CASES = list(DATA["case"].unique())


def _regress(case, collinear):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.regress(
            "y ~ x + z + w", data=DATA[DATA["case"] == case], collinear=collinear
        )


@pytest.mark.parametrize("case", CASES)
def test_omit_is_the_rule_of_lm(case):
    fit, ref = _regress(case, "omit"), R[case]
    assert set(fit.params.index) == set(ref["coef"])
    for name in ref["coef"]:
        # near collinearity costs digits in both programs: x and z of the
        # tightest designs carry six to seven
        assert fit.params[name] == pytest.approx(ref["coef"][name], rel=1e-6)
        assert fit.std_errors[name] == pytest.approx(ref["se"][name], rel=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_stata_is_the_rule_of_regress(case):
    fit = _regress(case, "stata")
    ref = {
        ("Intercept" if k == "_cons" else k): v
        for k, v in STATA[case].items()
        if v[1] != 0
    }
    assert set(fit.params.index) == set(ref)
    for name, (coef, se) in ref.items():
        assert fit.params[name] == pytest.approx(coef, rel=1e-6)
        assert fit.std_errors[name] == pytest.approx(se, rel=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_pinv_and_raise_agree_with_omit_on_the_rank(case):
    full = not R[case]["omitted"]
    if full:
        omit = _regress(case, "omit").params
        for rule in ("pinv", "raise"):
            np.testing.assert_allclose(_regress(case, rule).params, omit, rtol=1e-9)
    else:
        assert _regress(case, "pinv").model_info["rank_deficient"]
        with pytest.raises(sp.exceptions.NumericalInstability):
            _regress(case, "raise")
