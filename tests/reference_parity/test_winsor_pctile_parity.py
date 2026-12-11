"""``sp.winsor`` percentiles against Stata ``_pctile`` and R ``farr``.

Two references, both from real runs.

Stata 18 (``_fixtures/_generate_winsor_pctile_Stata.do``): ``_pctile``,
the routine ``winsor2`` calls, on ``x = 1..n`` for ``n = 2..120`` at every
whole percentile and at 0.5, 2.5, 97.5 and 99.5, and ``winsor2`` itself
on ``1..100`` at ``cuts(7 93)`` and ``cuts(29 57)``.  With ``P = n p / 100``
the percentile is the mean of two order statistics when ``P`` is a whole
number.  ``np.percentile(method="averaged_inverted_cdf")`` forms
``n * (p / 100)`` instead, 7.000000000000001 for ``n = 100, p = 7``, and
returned the 8th value where Stata returns 7.5.  The values are whole
numbers or halves, so the comparison is exact equality.

R 4.5.2 (``_fixtures/_generate_winsor_pctile_R.R``): ``quantile(type =
2)`` on the same grid, and ``farr::winsorize`` / ``farr::truncate`` on
``1..100`` at the same two pairs.  R forms ``n * (p / 100)`` with a fuzz
of four machine epsilons and differs from Stata at 13 of the 12,257 grid
points.  ``method='r'`` followed it from 1.46.4 to 1.50 and was removed in
1.51 (issue #60); the grid stays as the record of where the two differ.

SAS (``method='sas'``): the ``PROC UNIVARIATE`` documentation defines
``PCTLDEF=5``, the default, as the same type-2 rule with ``np = j + g`` and
the mean of two order statistics when ``g = 0``.  That rule is checked here
in exact rational arithmetic on the Stata grid.  One point is also measured:
SAS 9.4M9 (``_fixtures/_generate_winsor_pctile_SAS.sas``, run by Ian Gow for
issue #60) returns 7.5 for the 7th percentile of ``1..100``, with
``PCTLDEF=`` omitted and with ``PCTLDEF=5``, where R returns 8.  The grid
itself is not a SAS run.

R 4.5.2 with farr 1.0.9000 (``_fixtures/_generate_winsor_infinite_R.R``):
``farr::winsorize`` and ``farr::truncate`` on vectors holding ``-Inf`` and
``Inf``, which R counts as the smallest and largest values
(``include_infinite=True``).  Cut-offs are order statistics or the mean of
two, so the comparison is exact equality as well.
"""

from __future__ import annotations

import json
import math
import pathlib
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
_R = json.loads((_FIX / "winsor_infinite_R.json").read_text(encoding="utf-8"))
_CASES = sorted(k for k in _R if k != "versions")


def _num(values):
    """R's "Inf" / "-Inf" / "NA" / "NaN" strings back to floats."""
    return np.array([np.nan if v == "NA" else float(v) for v in values], dtype=float)


def _cuts(case):
    # round(): 100 * 0.025 is 2.5 but 100 * 0.07 is not 7
    return (round(100 * case["lo"], 10), round(100 * case["hi"], 10))


@pytest.mark.parametrize(
    "method, file",
    [
        ("stata", "winsor_pctile_Stata.csv"),
        ("sas", "winsor_pctile_Stata.csv"),
    ],
)
def test_percentile_is_the_reference_on_the_whole_grid(method, file):
    grid = pd.read_csv(_FIX / file)
    assert len(grid) == 119 * 103
    wrong = []
    for n, rows in grid.groupby("n"):
        df = pd.DataFrame({"x": np.arange(1.0, n + 1)})
        for p, want in zip(rows["p"], rows["pctile"]):
            # cuts=(p, 100): the minimum of the result is the p-th percentile
            got = sp.winsor(df, ["x"], cuts=(p, 100), method=method)["x_w"].min()
            if got != want:
                wrong.append((n, p, got, want))
    assert not wrong, wrong[:5]


def _pctldef5(n, p):
    """SAS ``PCTLDEF=5`` on ``1..n`` in exact arithmetic: ``n p / 100 = j +
    g``; the mean of the j-th and (j+1)-th values if ``g = 0``, else the
    (j+1)-th (PROC UNIVARIATE, "Calculating Percentiles")."""
    np_ = n * Fraction(str(p)) / 100
    j = math.floor(np_)
    if np_ == j:
        return float(Fraction(max(j, 1) + min(j + 1, n), 2))
    return float(j + 1)


def test_sas_is_the_documented_pctldef5_rule_in_exact_arithmetic():
    grid = pd.read_csv(_FIX / "winsor_pctile_Stata.csv")
    wrong = []
    for n, rows in grid.groupby("n"):
        df = pd.DataFrame({"x": np.arange(1.0, n + 1)})
        for p in rows["p"]:
            got = sp.winsor(df, ["x"], cuts=(p, 100), method="sas")["x_w"].min()
            if got != _pctldef5(n, p):
                wrong.append((n, p, got, _pctldef5(n, p)))
    assert not wrong, wrong[:5]
    # the case from issue #60: 1..100 at the 7th percentile
    assert _pctldef5(100, 7) == 7.5


_SAS = json.loads((_FIX / "winsor_pctile_SAS.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("setting", ["default", "pctldef5"])
def test_sas_matches_the_measured_sas_output(setting):
    # SAS 9.4M9, PROC UNIVARIATE PCTLPTS=7 on 1..100 (issue #60)
    want = _SAS["p7"][setting]
    df = pd.DataFrame({"x": np.arange(1.0, 101)})
    got = sp.winsor(df, ["x"], cuts=(_SAS["p"], 100), method="sas")["x_w"].min()
    assert got == want == 7.5


@pytest.mark.parametrize("method", ["r", "R"])
def test_method_r_is_removed_and_points_to_sas(method):
    df = pd.DataFrame({"x": np.arange(1.0, 101)})
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="removed") as err:
        sp.winsor(df, ["x"], cuts=(7, 93), method=method)
    assert "method='sas'" in err.value.recovery_hint


def test_stata_and_r_grids_differ_only_at_uncommon_percentiles():
    keys = ["n", "p"]
    both = pd.read_csv(_FIX / "winsor_pctile_Stata.csv").merge(
        pd.read_csv(_FIX / "winsor_pctile_R.csv"), on=keys, suffixes=("_stata", "_r")
    )
    differ = both[both["pctile_stata"] != both["pctile_r"]]
    assert len(both) == 119 * 103 and len(differ) == 13
    # none of them at the percentiles in common use
    assert not set(differ["p"]) & {1, 2.5, 5, 10, 90, 95, 97.5, 99}


@pytest.mark.parametrize(
    "method, file, lower",
    [
        ("stata", "winsor_pctile_winsor2_Stata.csv", 7.5),  # 7 and 8 averaged
        ("sas", "winsor_pctile_winsor2_Stata.csv", 7.5),  # PCTLDEF=5, g = 0
    ],
)
def test_winsor2_where_n_p_over_100_is_whole(method, file, lower):
    ref = pd.read_csv(_FIX / file)
    df = ref[["x"]].astype(float)
    a = sp.winsor(df, ["x"], cuts=(7, 93), method=method)["x_w"]
    b = sp.winsor(df, ["x"], cuts=(29, 57), method=method)["x_w"]
    c = sp.winsor(df, ["x"], cuts=(7, 93), trim=True, method=method)["x_tr"]
    for got, key in ((a, "x_a"), (b, "x_b"), (c, "x_c")):
        np.testing.assert_array_equal(got.to_numpy(), ref[key].to_numpy(float))
    assert (a.min(), a.max()) == (lower, 93.5)


@pytest.mark.parametrize("name", _CASES)
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("method", ["stata", "sas"])
def test_include_infinite_equals_farr(name, replace, method):
    case = _R[name]
    df = pd.DataFrame({"x": _num(case["x"])})
    for key, trim in (("w", False), ("t", True)):
        out = sp.winsor(
            df,
            ["x"],
            cuts=_cuts(case),
            trim=trim,
            replace=replace,
            method=method,
            include_infinite=True,
        )
        col = "x" if replace else "x_tr" if trim else "x_w"
        np.testing.assert_array_equal(out[col].to_numpy(), _num(case[key]))


@pytest.mark.parametrize("trim", [False, True])
def test_include_infinite_by_group_equals_farr_group_by_group(trim):
    names = [k for k in _CASES if (_R[k]["lo"], _R[k]["hi"]) == (0.01, 0.99)]
    assert len(names) >= 4
    df = pd.concat(
        [pd.DataFrame({"g": k, "x": _num(_R[k]["x"])}) for k in names],
        ignore_index=True,
    )
    want = np.concatenate([_num(_R[k]["t" if trim else "w"]) for k in names])
    out = sp.winsor(df, ["x"], by="g", trim=trim, replace=True, include_infinite=True)
    np.testing.assert_array_equal(out["x"].to_numpy(), want)


def test_include_infinite_changes_nothing_without_infinite_values():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    x[::37] = np.nan
    df = pd.DataFrame({"x": x, "g": np.arange(500) % 3})
    for kwargs in ({}, {"by": "g"}, {"trim": True}, {"cuts": (2.5, 97.5)}):
        pd.testing.assert_frame_equal(
            sp.winsor(df, ["x"], include_infinite=True, **kwargs),
            sp.winsor(df, ["x"], **kwargs),
        )


def test_include_infinite_needs_the_stata_percentile():
    df = pd.DataFrame({"x": [1.0, 2.0, np.inf]})
    with pytest.raises(sp.MethodIncompatibility, match="method='stata'"):
        sp.winsor(df, ["x"], method="linear", include_infinite=True)


def test_include_infinite_does_not_warn():
    import warnings

    df = pd.DataFrame({"x": [-np.inf, *range(100), np.inf]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = sp.winsor(df, ["x"], replace=True, include_infinite=True)
    assert (out["x"].min(), out["x"].max()) == (0.0, 99.0)


def test_transform_data_winsor_op_passes_include_infinite():
    from statspai.agent.workflow_tools import _apply_transform

    case = _R["both_tails"]
    df = pd.DataFrame({"x": _num(case["x"])})
    step = {"op": "winsor", "columns": ["x"], "include_infinite": True}
    out = _apply_transform(df, step)
    np.testing.assert_array_equal(out["x"].to_numpy(), _num(case["w"]))
