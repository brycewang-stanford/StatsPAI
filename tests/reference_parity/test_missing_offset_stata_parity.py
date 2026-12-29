"""Rows with a missing offset or exposure leave the sample, as in Stata 18.

The data have five rows without an exposure and one without the regressor, so
Stata uses 394 of 400. Reference values: ``_generate_stata_missing_offset.do``.
"""

import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "missing_offset_Stata.csv").set_index(["command", "term"])
CALLS = {
    "poisson": lambda d, kw: sp.poisson("y ~ x", d, **kw),
    "nbreg": lambda d, kw: sp.nbreg("y ~ x", d, **kw),
    "gnbreg": lambda d, kw: sp.gnbreg("y ~ x", d, **kw),
    "glm": lambda d, kw: sp.glm("y ~ x", d, family="poisson", **kw),
    "gee": lambda d, kw: sp.gee(
        "y ~ x", d, id="g", family="poisson", corstr="independence", **kw
    ),
    "xtpoisson": lambda d, kw: sp.xtpoisson(d, "y", ["x"], "g", **kw),
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "missing_offset_data.csv")


@pytest.mark.parametrize("name", list(CALLS))
@pytest.mark.parametrize("arg, column", [("offset", "o"), ("exposure", "e")])
def test_sample_and_estimates_equal_stata(data, name, arg, column):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        fit = CALLS[name](data, {arg: column})
    assert [m for m in map(str, (w.message for w in said)) if "5 row(s)" in m]
    b, se = fit.params, fit.std_errors
    const = [t for t in b.index if t in ("_cons", "Intercept", "const")][0]
    for term, ours in (("x", "x"), ("_cons", const)):
        ref = REF.loc[(f"{name}_{arg}", term)]
        assert ref["n"] == 394
        # both are iterated to a tight tolerance; the repository's gate is 1e-6
        assert float(b[ours]) == pytest.approx(ref["b"], rel=1e-6)
        # xtgee holds the scale at 1 in its default variance, sp.gee estimates
        # it, so the two standard errors are different quantities
        if name != "gee":
            assert float(se[ours]) == pytest.approx(ref["se"], rel=1e-6)
