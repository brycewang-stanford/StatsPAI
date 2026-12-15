"""``sp.mlogit(rrr=True)`` against the tables of Stata 18 ``mlogit, rrr``.

Reference: ``_fixtures/_generate_b7_rrr_Stata.do`` on ``b7_discrete.csv``
(synthetic), the rows of ``r(table)``.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
CASES = {
    "oim": {},
    "robust_90": {"robust": "robust", "alpha": 0.1},
    "cluster": {"cluster": "g"},
    "constrained": {"constraints": "[2]x1 = [3]x1"},
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "b7_discrete.csv")


def _stata(case):
    table = pd.read_csv(
        FIX / "b7_rrr_stata.csv", skipinitialspace=True, na_values=[".b", "."]
    ).query("case == @case")
    table = table[~table["name"].str.contains("o\\.")]
    term = [re.sub(r"^(\d):", r"[\1]", n) for n in table["name"]]
    return table.set_index(pd.Index(term)).drop(columns=["case", "name"])


def _fit(data, case, rrr=True):
    return sp.mlogit("y ~ x1 + x2 + b", data, base_value=1, rrr=rrr, **CASES[case])


@pytest.mark.parametrize("case", list(CASES))
def test_table_of_relative_risk_ratios(data, case):
    ref = _stata(case)
    ours = _fit(data, case).tidy().set_index("term")
    assert set(ours.index) == set(ref.index) and len(ref) == 12
    ours = ours.loc[ref.index]
    for mine, theirs in {
        "estimate": "b",
        "std_error": "se",
        "conf_low": "lo",
        "conf_high": "hi",
    }.items():
        np.testing.assert_allclose(ours[mine], ref[theirs], rtol=1e-8)
    # z and the p-value vanish with b: absolute accuracy of about 1e-8
    np.testing.assert_allclose(ours["statistic"], ref["z"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(ours["p_value"], ref["p"], rtol=1e-7, atol=1e-9)


def test_every_display_of_the_ratios_agrees(data):
    ratio, coef = _fit(data, "oim"), _fit(data, "oim", rrr=False)
    np.testing.assert_allclose(ratio.conf_int(), np.exp(coef.conf_int()), rtol=1e-12)
    np.testing.assert_allclose(
        ratio.conf_int(alpha=0.1), np.exp(coef.conf_int(alpha=0.1)), rtol=1e-12
    )
    np.testing.assert_allclose(ratio.pvalues, coef.pvalues, rtol=1e-10)
    ref = _stata("oim").loc["[2]x1"]
    line = next(v for v in ratio.summary().splitlines() if v.startswith("[2]x1"))
    shown = [float(v) for v in line.split()[1:]]
    assert shown == [round(v, 4) for v in ref]


def test_regtable_does_not_exponentiate_twice(data):
    ratio, coef = _fit(data, "oim"), _fit(data, "oim", rrr=False)
    for options in ({}, {"se_type": "ci"}, {"se_type": "ci", "alpha": 0.1}):
        expected = sp.regtable(coef, eform=True, **options).to_text()
        assert sp.regtable(ratio, eform=True, **options).to_text() == expected
        # the same numbers and the same footnote without the option
        assert sp.regtable(ratio, **options).to_text() == expected
    both = sp.regtable(coef, ratio, eform=[False, True]).to_text()
    row = next(v for v in both.splitlines() if v.startswith("[2]x1"))
    assert row.split() == ["[2]x1", "0.534***", "1.705***"]
    assert "Columns (2) report exp(b)" in both


def test_wald_tests_after_rrr_are_those_of_the_coefficients() -> None:
    """Stata's ``test`` / ``lincom`` after ``mlogit, rrr`` work on ``e(b)``;
    ``sp.test`` used the ratio and its standard error."""
    d = _ratio_frame()
    plain = sp.mlogit("m ~ x1 + x2", d)
    ratio = sp.mlogit("m ~ x1 + x2", d, rrr=True)
    for what in ("[1]x1 = 0", "[1]x1 = [2]x1"):
        a, b = sp.test(plain, what), sp.test(ratio, what)
        assert b["statistic"] == pytest.approx(a["statistic"], rel=1e-10)
    a, b = (sp.lincom(f, "[1]x1 - [2]x1") for f in (plain, ratio))
    assert b["estimate"] == pytest.approx(a["estimate"], rel=1e-10)
    assert b["se"] == pytest.approx(a["se"], rel=1e-10)


def _ratio_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(size=(n, 2))
    e = rng.gumbel(size=(n, 3))
    u = np.column_stack([e[:, 0], 0.3 * x[:, 0] + e[:, 1], -0.2 * x[:, 0] + e[:, 2]])
    return pd.DataFrame({"m": u.argmax(axis=1), "x1": x[:, 0], "x2": x[:, 1]})
