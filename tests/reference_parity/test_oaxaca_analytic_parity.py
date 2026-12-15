"""``sp.oaxaca(vce='analytic')`` against Stata ``oaxaca``'s default.

Jann's ``oaxaca`` uses the classical OLS covariance of the two group
regressions unless ``vce(robust)`` is given, and treats the covariate
means as estimated unless ``fixed`` is given. StatsPAI's default is HC1
with fixed means (``vce(robust) fixed``). ``vce='analytic'`` together
with ``means='stochastic'`` is Stata's default standard error.

Frozen reference: Stata 18 MP, ``oaxaca`` 4.1.1 run as a black box,
``_fixtures/_generate_oaxaca_analytic_Stata.do`` ->
``_fixtures/oaxaca_analytic_Stata.csv``, on ``card_1995.csv`` shipped
with the package. Every quantity is closed form given the group
regressions, so 1e-9 relative throughout. Track A module 30_oaxaca's
Stata default rows are checked as well.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "src" / "statspai" / "datasets" / "data"
X = ["educ", "exper", "expersq", "south", "smsa"]

_frame = pd.read_csv(HERE / "_fixtures" / "oaxaca_analytic_Stata.csv")
STATA = {(r.tag, r.kind, r.name): float(r.value) for r in _frame.itertuples()}

REFS = [(0, "ref0"), (1, "ref1"), ("reimers", "reimers"), ("cotton", "cotton")]


@pytest.fixture(scope="module")
def card():
    return pd.read_csv(DATA / "card_1995.csv")


def _fit(df, reference=0, means="stochastic", vce="analytic"):
    with contextlib.redirect_stdout(io.StringIO()):
        return sp.oaxaca(
            df,
            y="lwage",
            group="black",
            x=X,
            reference=reference,
            means=means,
            vce=vce,
        )


@pytest.mark.parametrize("reference, tag", REFS)
def test_twofold_matches_stata_default(card, reference, tag):
    o = _fit(card, reference).overall
    for part in ("explained", "unexplained"):
        assert o[part] == pytest.approx(STATA[(tag, "b", f"overall:{part}")], rel=1e-10)
        assert o[f"{part}_se"] == pytest.approx(
            STATA[(tag, "se", f"overall:{part}")], rel=1e-9
        )
    assert o["gap_se"] == pytest.approx(
        STATA[(tag, "se", "overall:difference")], rel=1e-9
    )


@pytest.mark.parametrize("reference, tag", REFS)
def test_detail_matches_stata_default(card, reference, tag):
    det = _fit(card, reference).detailed.set_index("variable")
    for v in X:
        assert det.loc[v, "contribution"] == pytest.approx(
            STATA[(tag, "b", f"explained:{v}")], rel=1e-9
        )
        assert det.loc[v, "se"] == pytest.approx(
            STATA[(tag, "se", f"explained:{v}")], rel=1e-9
        )


@pytest.mark.parametrize(
    "means, tag", [("stochastic", "threefold"), ("fixed", "threefold_fixed")]
)
def test_threefold_and_group_means(card, means, tag):
    res = _fit(card, 0, means=means)
    o = res.overall
    for part in ("endowments", "coefficients", "interaction"):
        assert o[f"{part}_se"] == pytest.approx(
            STATA[(tag, "se", f"overall:{part}")], rel=1e-9
        )
    gs = res.group_stats
    assert gs["mean_a_se"] == pytest.approx(
        STATA[(tag, "se", "overall:group_1")], rel=1e-9
    )
    assert gs["mean_b_se"] == pytest.approx(
        STATA[(tag, "se", "overall:group_2")], rel=1e-9
    )


@pytest.mark.parametrize(
    "reference, tag", [(0, "ref0_fixed"), ("cotton", "cotton_fixed")]
)
def test_fixed_means(card, reference, tag):
    res = _fit(card, reference, means="fixed")
    o = res.overall
    for part in ("explained", "unexplained"):
        assert o[f"{part}_se"] == pytest.approx(
            STATA[(tag, "se", f"overall:{part}")], rel=1e-9
        )
    det = res.detailed.set_index("variable")
    for v in X:
        assert det.loc[v, "se"] == pytest.approx(
            STATA[(tag, "se", f"explained:{v}")], rel=1e-9
        )


def test_track_a_30_oaxaca_stata_default_rows():
    """The Track A golden's Stata rows come from a bare ``oaxaca`` call."""
    df = pd.read_csv(ROOT / "tests" / "r_parity" / "data" / "30_oaxaca.csv")
    rows = json.loads(
        (
            ROOT / "tests" / "stata_parity" / "results" / "30_oaxaca_Stata.json"
        ).read_text(encoding="utf-8")
    )["rows"]
    st = {r["statistic"]: r for r in rows}
    with contextlib.redirect_stdout(io.StringIO()):
        o = sp.oaxaca(
            df,
            y="log_wage",
            group="female",
            x=["educ", "exper"],
            means="stochastic",
            vce="analytic",
        ).overall
    assert o["endowments_se"] == pytest.approx(
        st["explained_threefold_endowments"]["se"], rel=1e-9
    )
    assert o["coefficients_se"] == pytest.approx(st["unexplained"]["se"], rel=1e-9)


def test_default_is_robust_and_point_estimates_do_not_move(card):
    default = _fit(card, 0, means="fixed", vce="robust")
    plain = sp.oaxaca(card, y="lwage", group="black", x=X, reference=0)
    assert plain.vce == "robust"
    assert plain.overall == default.overall
    analytic = _fit(card, 0, means="fixed").overall
    for key in ("explained", "unexplained", "endowments", "interaction"):
        assert analytic[key] == pytest.approx(default.overall[key], rel=1e-14)


def test_invalid_and_unsupported_combinations_are_refused(card):
    with pytest.raises(MethodIncompatibility, match="vce="):
        _fit(card, 0, vce="hc3")
    with pytest.raises(MethodIncompatibility, match="pooled"):
        _fit(card, "pooled")
    with contextlib.redirect_stdout(io.StringIO()):
        text = _fit(card, 0).summary()
    assert "classical OLS" in text
    assert "(Stata: oaxaca ...)" in text
