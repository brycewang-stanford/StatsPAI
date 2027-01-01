"""``estat pretrend`` and ``estat attgt`` after Stata csdid 1.81 / csdid2 1.3.

The fits are the 34 command lines of ``csdid2_Stata_cases.csv``, compared
except for the three where csdid2 has standard errors of its own. After each,
``_generate_csdid_estat_Stata.do`` ran ``estat pretrend`` over all cells and
over seven windows, and after csdid2 ``estat attgt`` with two windows. The
``estat`` lines go through ``sp.from_stata`` here as well.

R ``did`` has the same test inside ``att_gt`` (``W``, ``Wpval``) and the same
cells, without a window; they are compared on ``cs_parity_R.json``.

``estat event, window()`` is compared on ``csdid_estat_event_Stata.csv``.

Tolerance 1e-6 relative against Stata, as for the cells behind the statistic.

Three things are not copied, and each is asserted below: the one-period shift
of csdid's ``window()`` after ``long2``, the stale result csdid2 shows for a
window without cells, and the degrees of freedom of a singular test.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

from .test_cs_parity_switch import _R
from .test_cs_parity_switch import _fit as _fit_mpdta
from .test_cs_parity_switch import _r_id, _rtol_r
from .test_csdid2_Stata_parity import CASES, OWN_SE, PANEL, _fit

FIX = Path(__file__).parent / "_fixtures"
TESTS = pd.read_csv(FIX / "csdid_estat_Stata.csv", skipinitialspace=True, na_values=".")
CELLS = pd.read_csv(FIX / "csdid_estat_attgt_Stata.csv", skipinitialspace=True)
EVENTS = pd.read_csv(FIX / "csdid_estat_event_Stata.csv", skipinitialspace=True)
RTOL = 1e-6
SAME = [c for c in CASES.index if c not in OWN_SE]


def _estat(case: str, line: str, shift: int = 0, shift_last: bool = True):
    """Run an ``estat`` line on a fit, by way of its translation."""
    out = sp.from_stata(line)
    assert out["ok"] and out["tool"] == "estat", out
    args = dict(out["arguments"])
    if shift:
        lo, hi = args["window"]
        args["window"] = (lo - shift, hi - shift if shift_last else hi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.estat(_fit(case)[0], **args)


def _shift(case: str) -> int:
    """csdid, long2 counts window() one period later than its event labels."""
    _, args = _fit(case)
    return int(args["parity"] == "stata" and args["base_period"] == "universal")


@pytest.mark.parametrize("case", SAME)
def test_pretrend_over_all_cells_and_every_window(case):
    rows = TESTS[TESTS["case"] == case]
    assert len(rows) == 8
    compared = 0
    for row in rows.itertuples():
        windowed = np.isfinite(row.lo)
        line = "estat pretrend"
        if windowed:
            line += f", window({row.lo:.0f} {row.hi:.0f})"
        shift = _shift(case) if windowed else 0
        if row.rc != 0 or row.df == 0:
            # csdid2 stops with r(111), csdid shows chi2(0) = 0
            with pytest.raises(DataInsufficient, match="no pre-treatment"):
                _estat(case, line, shift)
            continue
        ours = _estat(case, line, shift)
        assert ours["df"] == row.df and ours["statistic_label"] == f"chi2({row.df:.0f})"
        np.testing.assert_allclose(ours["statistic"], row.chi2, rtol=RTOL)
        np.testing.assert_allclose(ours["pvalue"], row.p, rtol=RTOL)
        compared += 1
    assert compared >= 4


@pytest.mark.parametrize("case", sorted(set(CELLS["case"]) - set(OWN_SE)))
def test_attgt_inside_a_window(case):
    for (lo, hi), rows in CELLS[CELLS["case"] == case].groupby(["lo", "hi"]):
        table = _estat(case, f"estat attgt, window({lo} {hi})")["table"]
        ours = table.set_index(["group", "time"])[["att", "se"]]
        assert len(ours) == len(rows)
        for row in rows.itertuples():
            g, first, last = map(int, re.findall(r"\d+", row.term))
            long_lead = last < g and _fit(case)[1]["base_period"] == "universal"
            b, se = ours.loc[(g, first if long_lead else last)]
            np.testing.assert_allclose(b, row.b, rtol=RTOL)
            np.testing.assert_allclose(se, row.se, rtol=RTOL)


def _event_time(term: str) -> int:
    sign = -1 if term[1] == "m" else 1
    return sign * int(term[2:])


@pytest.mark.parametrize("case", SAME)
def test_event_inside_a_window(case):
    """Stata's labels decide which of our event times a row belongs to."""
    for (lo, hi), rows in EVENTS[EVENTS["case"] == case].groupby(["lo", "hi"]):
        line = f"estat event, window({lo} {hi})"
        ours = _estat(case, line, _shift(case), shift_last=False)
        stata = rows.set_index("term")[["b", "se"]]
        pre = ours.model_info["pre_average"]
        for term, b, se in (
            ("Pre_avg", pre["estimate"], pre["se"]),
            ("Post_avg", ours.estimate, ours.se),
        ):
            np.testing.assert_allclose(b, stata.loc[term, "b"], rtol=RTOL)
            np.testing.assert_allclose(se, stata.loc[term, "se"], rtol=RTOL)
        stata = stata.drop(index=["Pre_avg", "Post_avg"])
        stata.index = [_event_time(t) for t in stata.index]
        table = ours.detail.set_index("relative_time")
        assert sorted(table.index) == sorted(stata.index)
        np.testing.assert_allclose(table["att"], stata["b"][table.index], rtol=RTOL)
        np.testing.assert_allclose(table["se"], stata["se"][table.index], rtol=RTOL)


@pytest.mark.parametrize("case", _R, ids=_r_id)
def test_both_against_r_did(case):
    fit = _fit_mpdta(
        case["panel"],
        covariates=case["covariates"],
        notyet=case["control_group"] == "notyettreated",
        cluster=case["cluster"],
        anticipation=case["anticipation"],
        parity="r",
    )
    rtol = _rtol_r(case["covariates"])
    ours = sp.estat(fit, "pretrend", print_results=False)
    np.testing.assert_allclose(ours["statistic"], np.ravel(case["W"])[0], rtol=rtol)
    # R rounds this p-value to five decimals
    assert round(ours["pvalue"], 5) == pytest.approx(
        np.ravel(case["Wpval"])[0], abs=1e-12
    )
    table = sp.estat(fit, "attgt", print_results=False)["table"]
    table = table.set_index(["group", "time"]).loc[
        list(zip(case["group"], case["time"]))
    ]
    np.testing.assert_allclose(table["att"], case["att"], rtol=rtol)
    np.testing.assert_allclose(table["se"], case["se"], rtol=rtol)


def test_attgt_lists_the_cells_with_normal_intervals():
    fit, _ = _fit("dripw")
    table = _estat("dripw", "estat attgt")["table"]
    for column in ("att", "se", "pvalue", "ci_lower", "ci_upper"):
        np.testing.assert_allclose(table[column], fit.detail[column], rtol=1e-12)
    wide = sp.estat(fit, "attgt", alpha=0.01, print_results=False)["table"]
    assert (wide["ci_lower"] < table["ci_lower"]).all()


def test_the_window_of_csdid_long2_is_one_period_late():
    """The cell g = 2003, t = 2001 is event time -2 in every table of csdid;
    its ``estat pretrend`` finds it under window(-1 -1)."""
    fit, _ = _fit("v1long2")
    with pytest.warns(UserWarning, match="one period later"):
        event = sp.estat(fit, "event", window=(-4, 2), print_results=False)
    asked = EVENTS[(EVENTS["case"] == "v1long2") & (EVENTS["lo"] == -3)]
    assert list(event.detail["relative_time"]) == [-4, -3, -2, 0, 2]
    assert list(asked["term"][2:]) == ["Tm4", "Tm3", "Tm2", "Tp0", "Tp2"]
    with pytest.warns(UserWarning, match="one period later"):
        ours = sp.estat(fit, "pretrend", window=(-2, -2), print_results=False)
    z = fit.detail.set_index(["group", "time"]).loc[(2003, 2001)]
    np.testing.assert_allclose(ours["statistic"], (z["att"] / z["se"]) ** 2, rtol=1e-10)
    stata = TESTS[(TESTS["case"] == "v1long2") & (TESTS["hi"] == -1)]
    stata = stata[stata["lo"] == -1].iloc[0]
    np.testing.assert_allclose(ours["statistic"], stata["chi2"], rtol=RTOL)
    # csdid2 and csdid without long2 need no shift, and get no warning
    for case in ("dripw", "v1"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sp.estat(_fit(case)[0], "pretrend", window=(-2, -2), print_results=False)
            sp.estat(_fit(case)[0], "event", window=(-2, 2), print_results=False)
    with warnings.catch_warnings():  # nothing before treatment in the window
        warnings.simplefilter("error")
        sp.estat(fit, "event", window=(0, 2), print_results=False)


def test_the_whole_test_is_the_one_the_fit_reports():
    for case in ("dripw", "cluster", "v1rc"):
        stored = _fit(case)[0].model_info["pretrend_test"]
        ours = _estat(case, "estat pretrend")
        np.testing.assert_allclose(ours["statistic"], stored["statistic"], rtol=1e-12)
        np.testing.assert_allclose(ours["pvalue"], stored["pvalue"], rtol=1e-12)
    # without parity= the p-value is the small-sample F of the fit
    plain = sp.callaway_santanna(PANEL, y="y", g="g", t="t", i="id")
    ours = sp.estat(plain, "pretrend", print_results=False)
    assert ours["pvalue_method"] == "hotelling_f"
    assert ours["pvalue"] == ours["pvalue_f"] > ours["pvalue_chi2"]


def test_few_units_make_the_test_singular_and_say_so():
    """Three controls and three treated units: Stata prints chi2(4) = 50.136
    from three of four cells; dropping another cell gives another number."""
    rank = PANEL.groupby("g")["id"].rank("dense")
    size = PANEL["g"].map({0: 3, 2003: 2, 2006: 1}).fillna(0)
    few = PANEL[rank <= size]
    args = sp.from_stata("csdid2 y, ivar(id) time(t) gvar(g)")["arguments"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.callaway_santanna(few, **args)
    with pytest.warns(UserWarning, match="only 3 of the 4"):
        ours = sp.estat(fit, "pretrend", print_results=False)
    assert ours["df"] == 3 and ours["n_cells"] == 4


def test_a_session_runs_the_lines_after_the_fit_and_stores_r():
    line = "csdid2 y x, ivar(id) time(t) gvar(g) agg(event)"
    session = line + "\nestat pretrend\ndisplay r(chi2)"
    gold = TESTS[(TESTS["case"] == "dripw") & TESTS["lo"].isna()].iloc[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = sp.stata(line + "\nestat pretrend", PANEL)
        shown = sp.stata(session, PANEL)
    np.testing.assert_allclose(ours["statistic"], gold["chi2"], rtol=RTOL)
    np.testing.assert_allclose(float(str(shown).split()[-1]), gold["chi2"], rtol=1e-5)


def test_results_without_cells_are_refused():
    fit, _ = _fit("dripw")
    with pytest.raises(MethodIncompatibility, match="ATT"):
        sp.estat(sp.aggte(fit, type="dynamic"), "pretrend", print_results=False)
    with pytest.raises(MethodIncompatibility, match="two event times"):
        sp.estat(fit, "pretrend", window=(-1,), print_results=False)
    with pytest.raises(DataInsufficient, match="event time"):
        sp.estat(fit, "attgt", window=(7, 9), print_results=False)
