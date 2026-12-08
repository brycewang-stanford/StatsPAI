"""Hausman IIA test after ``mlogit`` against Stata 18 ``hausman, alleqs``.

Reference: ``_fixtures/_generate_hausman_mlogit_stata.do`` (data generated
and exported by Stata; the JSON holds ``r(chi2)`` / ``r(df)`` of
``hausman partial full, alleqs constant`` and ``hausman partial full,
alleqs``). ``partial`` is the model refitted without alternative 2.

The constants of a multi-equation fit carry an equation prefix
(``[1]_cons``). StatsPAI 1.48.0 recognised only a bare ``_cons``:
``constant=True`` refused and ``constant=False`` compared the constants
anyway (Hardin & Hilbe 4e, section 15.1.6).

Budget: the default 1e-6 relative (observed 4e-7 with the constants,
8e-8 without). The degrees of freedom match exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REL = 1e-6


@pytest.fixture(scope="module")
def stata():
    return json.loads((FIX / "hausman_mlogit_stata.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fits():
    data = pd.read_csv(FIX / "hausman_mlogit_data.csv")
    full = sp.mlogit("y ~ x1 + x2", data=data, base_value=4)
    partial = sp.mlogit("y ~ x1 + x2", data=data[data["y"] != 2], base_value=4)
    return partial, full


def test_constant_true_matches_alleqs_constant(stata, fits):
    out = sp.hausman(*fits, constant=True)
    ref = stata["alleqs_constant"]
    assert out["df"] == ref["df"] == 6
    assert out["statistic"] == pytest.approx(ref["chi2"], rel=REL)
    assert sum(str(n).endswith("_cons") for n in out["table"].index) == 2


def test_constant_false_drops_every_equation_constant(stata, fits):
    out = sp.hausman(*fits, constant=False)
    ref = stata["alleqs"]
    assert out["df"] == ref["df"] == 4
    assert out["statistic"] == pytest.approx(ref["chi2"], rel=REL)
    assert not any(str(n).endswith("_cons") for n in out["table"].index)
