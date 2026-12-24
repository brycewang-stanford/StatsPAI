"""Margins at chosen values and at the means after choice models.

* ``sp.clogit(alt=)``: Stata 18 ``cmclogit`` + ``margins, at()`` and
  ``asclogit`` + ``estat mfx``.
* ``sp.mprobit``: ``cmmprobit`` + ``margins, at()`` and ``asmprobit`` +
  ``estat mfx``, three alternatives with independent errors. Stata
  simulates the likelihood (10,000 Hammersley points) where StatsPAI
  integrates, which leaves up to 1.4e-6 (with 2,000
  points it was 1e-5).
* ``sp.nlogit``: Stata refuses ``margins`` after ``nlogit``. The do-file
  therefore averages Stata's own ``predict`` after perturbing the data and
  ``e(b)`` by four-point stencils, and applies the delta method to them.

Do-file: ``_fixtures/_generate_choice_margins_Stata.do``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
ORDER = ["outcome", "alternative"]


def _reference():
    text = (FIX / "choice_margins_Stata.csv").read_text(encoding="utf-8")
    cells, scalars = {}, {}
    for line in text.splitlines():
        kind, *rest = line.split("|")
        if kind == "L":
            scalars[rest[0]] = float(rest[1])
        elif kind == "N":
            cells.setdefault("nlogit", []).append([float(v) for v in rest[1:]])
        else:
            cells.setdefault(rest[0], []).append([float(v) for v in rest[-2:]])
    return {k: np.array(v) for k, v in cells.items()}, scalars


CELLS, SCALARS = _reference()


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "ldv_margins_choice.csv")


@pytest.fixture(scope="module")
def three(data) -> pd.DataFrame:
    d = data[data.altn < 4]
    return d[d.groupby("id").ch.transform("sum") == 1]


@pytest.fixture(scope="module")
def clogit(data):
    return sp.clogit(
        "ch ~ cost + time",
        data=data,
        group="id",
        alt="altn",
        case_vars=["inc"],
        base=1,
    )


@pytest.fixture(scope="module")
def mprobit(three):
    return sp.mprobit(
        three,
        y="ch",
        x=["cost", "time"],
        case_vars=["inc"],
        chid="id",
        alt="altn",
        base=1,
        scale=2,
        correlation="independent",
        stddev="homoskedastic",
    )


@pytest.fixture(scope="module")
def nlogit(data):
    return sp.nlogit(
        data,
        y="ch",
        x=["cost", "time"],
        chid="id",
        alt="altn",
        nests={"air": [1], "ground": [2, 4], "car": [3]},
        case_vars=["inc"],
    )


def _check(table: pd.DataFrame, tag: str, rel: float) -> None:
    ref = CELLS[tag]
    value = "margin" if "margin" in table else "dy/dx"
    assert len(table) == len(ref)
    np.testing.assert_allclose(table[value], ref[:, 0], rtol=rel)
    np.testing.assert_allclose(table["se"], ref[:, 1], rtol=rel)


# 1e-7: both programs converge the same concave likelihood
@pytest.mark.parametrize(
    "prefix,rel", [("", 1e-7), ("mp_", 1e-6)], ids=["clogit", "mprobit"]
)
def test_margins_at_a_value_match_stata(
    data, three, clogit, mprobit, prefix, rel
) -> None:
    fit, d = (mprobit, three) if prefix else (clogit, data)
    at = {"cost": 2}
    each = sp.margins_at(fit, d, at=at).sort_values(ORDER)
    _check(each, prefix + "at_each", rel)
    together = sp.margins_at(fit, d, at=at, alternative="simultaneous")
    _check(together, prefix + "at_sim", rel)
    slope = sp.margins(fit, d, variables=["cost"], at=at).sort_values(ORDER)
    _check(slope, "mp_dcost" if prefix else "dcost_each", rel)


def test_clogit_margins_at_one_alternative_and_a_case_value(data, clogit) -> None:
    _check(sp.margins_at(clogit, data, at={"cost": 2}, alternative=3), "at_3", 1e-7)
    _check(sp.margins_at(clogit, data, at={"inc": 3}), "at_inc", 1e-7)
    t = sp.margins(clogit, data, variables=["inc"], at={"cost": 2})
    _check(t.sort_values(ORDER), "dinc_each", 1e-7)
    t = sp.margins(clogit, data, variables=["time", "inc"], at={"inc": 3})
    time, inc = t[t.variable == "time"].sort_values(ORDER), t[t.variable == "inc"]
    _check(pd.concat([time, inc]), "d_inc3", 1e-7)


def test_mprobit_margins_of_a_case_variable(three, mprobit) -> None:
    assert mprobit.model_info["ll"] == pytest.approx(SCALARS["mprobit_ll"], abs=3e-4)
    _check(sp.margins_at(mprobit, three, at={}), "mp_pred", 1e-6)
    t = sp.margins(mprobit, three, variables=["inc"], at={"inc": 3})
    _check(t, "mp_dinc", 1e-6)


@pytest.mark.parametrize(
    "tag,at,rel",
    [
        ("mfx", None, 1e-7),
        ("mfxat", {"inc": 4, "cost": {2: 3}}, 1e-7),
        ("mp_mfx", None, 2e-6),
    ],
)
def test_effects_at_the_means_match_estat_mfx(
    data, three, clogit, mprobit, tag, at, rel
) -> None:
    fit, d = (mprobit, three) if tag == "mp_mfx" else (clogit, data)
    t = sp.margins(fit, d, method="mem", at=at)
    # estat mfx lists, outcome by outcome, each alternative's cost, each
    # alternative's time, then the case variable
    t["block"] = t.variable.map({"cost": 0, "time": 1, "inc": 2})
    _check(t.sort_values(["outcome", "block", "alternative"]), tag, rel)


def test_nlogit_predictions_match_stata(data, nlogit) -> None:
    assert nlogit.model_info["ll"] == pytest.approx(SCALARS["ll"], rel=1e-11)
    d = data.sort_values(["id", "altn"]).reset_index(drop=True)
    ref = pd.read_csv(FIX / "nlogit_predict_Stata.csv").sort_values(["id", "altn"])
    for what, column, tol in (("mean", "p0", 2e-8), ("condp", "c0", 2e-8)):
        np.testing.assert_allclose(nlogit.predict(d, what=what), ref[column], atol=tol)
    np.testing.assert_allclose(nlogit.predict(d, what="iv"), ref["iv0"], atol=2e-7)


def test_nlogit_margins_match_stata_predict_differentiated(data, nlogit) -> None:
    level = sp.margins_at(nlogit, data, at={})
    cost = sp.margins(nlogit, data, variables=["cost"])
    inc = sp.margins(nlogit, data, variables=["inc"])
    est = np.r_[level["margin"], cost["dy/dx"], inc["dy/dx"]]
    se = np.r_[level["se"], cost["se"], inc["se"]]
    ref = CELLS["nlogit"]
    assert ref.shape == (24, 2)
    np.testing.assert_allclose(est, ref[:, 0], rtol=1e-7)
    np.testing.assert_allclose(se, ref[:, 1], rtol=2e-7)


def test_nlogit_effects_at_the_means_are_derivatives_of_one_case(data, nlogit) -> None:
    """``method='mem'``: one case, every regressor at its mean by
    alternative. Checked by differencing ``predict`` on that case."""
    means = data.groupby("altn")[["cost", "time", "inc"]].mean().reset_index()
    case = means.assign(id=1)
    t = sp.margins(nlogit, data, variables=["cost"], method="mem")
    h = 1e-5
    for k in (1, 2):
        up, down = case.copy(), case.copy()
        up.loc[up.altn == k, "cost"] += h
        down.loc[down.altn == k, "cost"] -= h
        slope = (nlogit.predict(up) - nlogit.predict(down)) / (2 * h)
        ours = t[t.alternative == k].sort_values("outcome")["dy/dx"]
        # central difference: rounding error of order 1e-16 / h
        np.testing.assert_allclose(ours, np.asarray(slope), atol=1e-9)
