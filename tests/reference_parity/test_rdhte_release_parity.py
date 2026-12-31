"""``sp.rdhte`` / ``sp.rdbwhte`` with ``rdrobust_version=`` against R and Stata.

``rdhte`` takes its bandwidths from the installed ``rdrobust``. R ``rdhte``
0.2.0 was run with releases 4.0.0, 4.1.1 and 4.1.4, Stata ``rdhte`` 0.2.1 with
11.1.1 (the conventions of 4.1.1) and 11.1.3 (4.1.4); it does not run on an
older one (``_fixtures/_generate_rdhte_release_R.R`` and
``_generate_rdhte_release_Stata.do``). Twenty cells: a continuous and a 0/1
moderator, four variances, three kernels, two orders, three selectors, clusters,
on a running variable with two decimals. The two hc0 cells have no Stata side:
its ``vce(hc0)`` reports the ``vce(hc1)`` numbers.

4.0.0 and the later releases differ by 1e-8 to 1e-7 here even with repeated
values, because rdhte has no nearest-neighbour variance. The tolerance, 1e-9
relative, is below that, so the test tells the two apart. 4.1.1 and 4.1.4 give
the same numbers in both programs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
#: file: the release whose conventions it follows
PROGRAMS = {
    "R_4.0.0": "4.0.0",
    "R_4.1.1": "4.1.1",
    "R_4.1.4": "4.1.4",
    "Stata_11.1.1": "4.1.1",
    "Stata_11.1.3": "4.1.4",
}
REFERENCE = {
    name: pd.read_csv(
        HERE / f"rdhte_release_{name}.csv", keep_default_na=False, skipinitialspace=True
    )
    for name in PROGRAMS
}
CELLS = REFERENCE["R_4.1.4"].drop_duplicates("cell").set_index("cell")
KERNEL = {"tri": "triangular", "uni": "uniform", "epa": "epanechnikov"}


@pytest.fixture(scope="module")
def data():
    frame = pd.read_csv(HERE / "rd_iv_hte.csv")
    return frame.assign(x=frame["x"].round(2))


def _call(cell):
    row = CELLS.loc[cell]
    kw = dict(
        y="y",
        x="x",
        z=row["moderator"],
        kernel=KERNEL[row["kernel"]],
        bwselect=row["bwselect"],
        p=int(row["p"]),
    )
    if row["vce"]:
        kw["vce"] = row["vce"]
    if row["cluster"]:
        kw["cluster"] = "cl"
    return kw


def _bandwidths(data, **kw):
    h = sp.rdbwhte(data, **kw)
    return [h, h] if np.isscalar(h) else h[["h_left", "h_right"]].to_numpy().ravel()


def _fit(data, **kw):
    fit = sp.rdhte(data, **kw)
    out = {k: fit.model_info[k] for k in ("coef", "coef_bc", "se_rb")}
    if kw["z"] == "zb":  # one row per group; with a slope, rows are values of z
        rows = fit.detail
        out["pv"] = rows["pvalue"]
        out["lo"], out["up"] = rows["ci_lower"], rows["ci_upper"]
        out["ci"] = rows[["ci_lower", "ci_upper"]].to_numpy().ravel()
    return out


def _compare(ours, program, cell):
    rows = REFERENCE[program]
    rows = rows[rows["cell"] == cell]
    seen = 0
    for what, got in ours.items():
        want = rows.loc[rows["what"] == what, "value"].to_numpy(float)
        if len(want):
            np.testing.assert_allclose(got, want, rtol=1e-9, err_msg=what)
            seen += 1
    return seen


PAIRS = [
    (program, cell)
    for program in PROGRAMS
    for cell in CELLS.index
    if cell in set(REFERENCE[program]["cell"])
]


@pytest.mark.parametrize("program, cell", PAIRS)
def test_rdbwhte_follows_the_release(program, cell, data):
    h = _bandwidths(data, **_call(cell), rdrobust_version=PROGRAMS[program])
    assert _compare({"h": h}, program, cell) == 1


@pytest.mark.parametrize("program, cell", PAIRS)
def test_rdhte_follows_the_release(program, cell, data):
    kw = _call(cell)
    ours = _fit(data, **kw, rdrobust_version=PROGRAMS[program])
    groups = kw["z"] == "zb"
    # R has the two limits in one matrix, Stata in two
    more = (2 if program.startswith("R") else 3) if groups else 0
    assert _compare(ours, program, cell) == 3 + more


@pytest.mark.parametrize("cell", [1, 8, 11, 20])
def test_the_default_is_the_current_release(cell, data):
    kw = _call(cell)
    new = dict(kw, rdrobust_version="4.1.4")
    np.testing.assert_array_equal(_bandwidths(data, **kw), _bandwidths(data, **new))
    ours, named = _fit(data, **kw), _fit(data, **new)
    for what in ours:
        np.testing.assert_array_equal(ours[what], named[what])


def test_the_tolerance_tells_the_releases_apart():
    old, new = (
        REFERENCE[r].query("what == 'h'")["value"].to_numpy(float)
        for r in ("R_4.0.0", "R_4.1.4")
    )
    gap = np.abs(old / new - 1)
    assert 1e-8 < np.max(gap) < 1e-6 and np.mean(gap > 1e-9) > 0.5
