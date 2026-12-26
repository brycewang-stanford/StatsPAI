"""``sp.zip_model`` / ``sp.zinb`` with a separated inflation part, against Stata.

The likelihood of these fits has no maximum: some inflation coefficients run
to infinity. Stata's ``zip`` / ``zinb`` stop on the way, at a point set by
their tolerances. The reference holds the separated coefficients far out with
``constraints()``, which leaves an ordinary maximisation of the limit model
(``_fixtures/_generate_zi_separated_Stata.do``), so every other number has one
value and is compared at 1e-6.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning

FIXTURES = Path(__file__).parent / "_fixtures"
RTOL = 1e-6

# case: function, outcome, count and inflation regressors, separated terms
CASES = {
    "zip_group": ("zip_model", "y1", ["x", "s"], ["x", "s"], ["inflate:s"]),
    "zinb_group": ("zinb", "y2", ["x", "s"], ["x", "s"], ["inflate:s"]),
    "zip_complete": (
        "zip_model",
        "y3",
        ["x"],
        ["w"],
        ["inflate:Intercept", "inflate:w"],
    ),
    "zip_none": ("zip_model", "y4", ["x"], [], ["inflate:Intercept"]),
    "zinb_pattern": (
        "zinb",
        "y5",
        ["x", "a", "b"],
        ["x", "a", "b"],
        ["inflate:Intercept", "inflate:a", "inflate:b"],
    ),
    "zip_empty": ("zip_model", "y6", ["x", "g"], ["x"], ["g"]),
}
VCE = {
    "oim": {},
    "robust": {"robust": "robust"},
    "cluster": {"cluster": "id"},
}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "zi_separated_data.csv")


@pytest.fixture(scope="module")
def stata() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "zi_separated_stata.csv")


def _label(name: str) -> str:
    if name == "ll" or "lnalpha" in name:
        return "ll" if name == "ll" else "ln_alpha"
    equation, term = name.split(":")
    term = "Intercept" if term == "_cons" else term
    return f"inflate:{term}" if equation == "inflate" else term


@pytest.mark.parametrize("vce", list(VCE))
@pytest.mark.parametrize("case", list(CASES))
def test_limit_fit_matches_stata(case, vce, data, stata):
    fn, y, x, inflate, separated = CASES[case]
    with pytest.warns(ConvergenceWarning, match="separation"):
        fit = getattr(sp, fn)(data=data, y=y, x=x, inflate=inflate, **VCE[vce])
    assert fit.model_info["separated_terms"] == separated
    assert fit.model_info["converged"]
    ref = stata[(stata["case"] == case) & (stata["vce"] == vce)]
    ref = ref.assign(term=ref["name"].map(_label)).set_index("term")
    assert fit.model_info["ll"] == pytest.approx(ref.loc["ll", "b"], rel=1e-10)
    compared = [t for t in fit.params.index if t not in separated]
    assert set(compared) <= set(ref.index)
    for term in compared:
        assert fit.params[term] == pytest.approx(ref.loc[term, "b"], rel=RTOL), term
        assert fit.std_errors[term] == pytest.approx(
            ref.loc[term, "se"], rel=RTOL
        ), term


def test_estimable_combination_of_separated_terms(data, stata):
    """Constant and ``b`` have no finite estimates, their sum has one."""
    fn, y, x, inflate, _ = CASES["zinb_pattern"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = getattr(sp, fn)(data=data, y=y, x=x, inflate=inflate)
    ref = stata[(stata["case"] == "zinb_pattern") & (stata["vce"] == "oim")]
    ref = ref.set_index("name")
    # b is held at -45 in the reference
    assert fit.params["inflate:Intercept"] + fit.params["inflate:b"] == pytest.approx(
        ref.loc["inflate:_cons", "b"] - 45.0, rel=RTOL
    )
    point = pd.DataFrame({"x": [0.0], "a": [0], "b": [1]})
    band = fit.predict(point, what="confidence", of="inflate")
    pi = band["yhat"].iloc[0]
    # delta method: se(pi) = pi (1 - pi) se(index)
    assert band["se"].iloc[0] == pytest.approx(
        pi * (1 - pi) * ref.loc["inflate:_cons", "se"], rel=RTOL
    )
