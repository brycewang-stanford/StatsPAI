"""``sp.hausman`` between two stored fits against Stata 18 ``hausman``.

Data: ``_fixtures/hausman_data.csv`` (two 100 x 8 panels, written by
``_generate_hausman_stata.do``). Reference:
``_fixtures/hausman_generic_Stata.txt`` from
``_generate_hausman_generic_Stata.do``: ``hausman fe re`` and
``hausman fe ols`` after ``xtreg, fe`` / ``xtreg, re`` / ``regress``, each
plain, with ``sigmamore`` and with ``sigmaless``.

Budget: 1e-8 relative on the statistic (observed about 1e-12; the statistic
inverts a difference of two covariance matrices, which loses a few digits)
and 1e-7 on the p-value. Where the plain statistic is negative Stata prints
it and a p-value of 1; here the p-value is missing and the test is reported
as inconclusive, so only the statistic is compared.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def stata():
    text = (FIX / "hausman_generic_Stata.txt").read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines()[1:]:
        key, value = line.split()
        out[key] = float(value)
    return out


@pytest.fixture(scope="module")
def fits():
    data = pd.read_csv(FIX / "hausman_data.csv")
    out = {}
    for p in "ab":
        df = data.rename(columns={f"x1{p}": "x1", f"y{p}": "y"})
        kw = dict(entity="id", time="year")
        out[p] = {
            "fe": sp.panel(df, "y ~ x1 + x2", method="fe", **kw),
            "re": sp.panel(df, "y ~ x1 + x2", method="re", **kw),
            "ols": sp.regress("y ~ x1 + x2", data=df),
        }
    return out


@pytest.mark.parametrize("panel", ["a", "b"])
@pytest.mark.parametrize("efficient", ["re", "ols"])
@pytest.mark.parametrize("option", ["none", "sigmamore", "sigmaless"])
def test_hausman_matches_stata(stata, fits, panel, efficient, option):
    key = f"{panel}.fe_{efficient}.{option}"
    kw = {} if option == "none" else {option: True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.hausman(fits[panel]["fe"], fits[panel][efficient], **kw)
    assert out["df"] == stata[f"{key}.df"]
    assert out["statistic"] == pytest.approx(stata[f"{key}.chi2"], rel=1e-8)
    if stata[f"{key}.chi2"] < 0:
        assert math.isnan(out["pvalue"])
    else:
        assert out["pvalue"] == pytest.approx(stata[f"{key}.p"], rel=1e-7)
