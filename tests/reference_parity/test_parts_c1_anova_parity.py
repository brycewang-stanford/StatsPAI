"""``sp.anova`` with collinear terms against Stata ``anova``, R ``anova`` and
``car::Anova(type = 2)``.

References: ``_fixtures/_generate_parts_c1_anova.do`` and ``.R``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
# Stata's a##b lists the interaction before the covariates that follow it
FORMULAS = [
    "y ~ C(c) + x + x2",
    "y ~ C(c) + x2 + x",
    "y ~ C(c) + x + x2 + w",
    "y ~ C(c) + x + w + xw",
    "y ~ C(c) + xw + x + w",
    "y ~ C(c) + x + C(c):x + x2",
    "y ~ C(c) + x + C(c):x + C(c):x2",
    "y ~ C(c) + g + x",
    "y ~ C(a) + C(b) + C(a):C(b) + x + x2",
    "y ~ C(c) + C(ab) + x",
]


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIX / "parts_m1_anova.csv")
    return d.assign(x2=2 * d.x, xw=d.x + d.w, g=d.c**2, ab=(d.c == 3).astype(int))


@pytest.fixture(scope="module")
def stata():
    return pd.read_csv(
        FIX / "parts_c1_anova_Stata.csv", na_values=["."], skipinitialspace=True
    )


def _anova(formula, data, typ):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sp.StatsPAIWarning)
        return sp.anova(formula, data=data, typ=typ)


@pytest.mark.parametrize("typ", [1, 3])
@pytest.mark.parametrize("case", range(len(FORMULAS)))
def test_the_term_written_first_is_kept_as_in_stata(data, stata, case, typ):
    want = stata[(stata["key"] == case + 1) & (stata["seq"] == typ)]
    got = _anova(FORMULAS[case], data, typ)
    assert got["df"].tolist() == want["df"].tolist()
    assert 0 in got["df"].tolist()
    assert got["sum_sq"].to_numpy() == pytest.approx(
        want["ss"].fillna(0).to_numpy(), rel=1e-9, abs=1e-12
    )
    assert got["F"].to_numpy() == pytest.approx(
        want["F"].to_numpy(), rel=1e-9, nan_ok=True
    )


def test_r_sequential_and_car_type_2(data):
    ref = json.loads((FIX / "parts_c1_anova_R.json").read_text(encoding="utf-8"))
    for formula, want in ref.items():
        ours = formula.replace("c ", "C(c) ", 1)
        two = _anova(ours, data, 2)
        # patsy's ':' term order is the formula's; R puts interactions last
        names = [t.replace("C(c)", "c") for t in two.index[:-1]] + ["Residuals"]
        two.index = names
        assert two.loc[want["term"], "df"].tolist() == want["df"]
        ss = [0.0 if v is None else v for v in want["ss"]]
        assert two.loc[want["term"], "sum_sq"].to_numpy() == pytest.approx(ss, rel=1e-9)
        assert "aliased" in want["type3"]  # car refuses type III here
        one = _anova(ours, data, 1)
        one.index = names
        one = one.loc[one["df"] > 0]  # R's table has no row for them
        assert sorted(one.index) == sorted(want["seq"]["term"])
        assert one.loc[want["seq"]["term"], "df"].tolist() == want["seq"]["df"]
        assert one.loc[want["seq"]["term"], "sum_sq"].to_numpy() == pytest.approx(
            want["seq"]["ss"], rel=1e-9
        )


def test_weights_and_scaling_do_not_change_which_term_is_kept(data):
    a = _anova("y ~ C(c) + x + x2", data.assign(x2=1e6 * data.x), 3)
    b = _anova("y ~ C(c) + x", data, 3)
    assert a.loc["x", "sum_sq"] == pytest.approx(b.loc["x", "sum_sq"], rel=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sp.StatsPAIWarning)
        a = sp.anova("y ~ C(c) + x + x2", data=data, weights="w")
    b = sp.anova("y ~ C(c) + x", data=data, weights="w")
    assert a.loc["x", "F"] == pytest.approx(b.loc["x", "F"], rel=1e-9)
