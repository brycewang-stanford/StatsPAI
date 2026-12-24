"""Margins after ``sp.survreg`` and ``sp.stintreg`` against Stata 18
``streg`` / ``stintreg`` + ``margins``.

Six distributions, both metrics of the Weibull, gamma and inverse Gaussian
frailty, interval-censored durations; predictive margins, ``dydx()``,
``at()``, ``atmeans``.
Do-file: ``_fixtures/_generate_survreg_margins_Stata.do``.

Stata's derivatives are numerical. The derivative of the median (or mean)
log time is a coefficient of the accelerated failure-time form, so its
standard error must be that coefficient's; Stata reports it 3.5e-6 off in
the proportional-hazards metric, and
``test_log_time_slope_is_the_aft_coefficient`` holds StatsPAI to 1e-10.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
PH = ("exponential", "weibull", "gompertz")


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "ldv_margins_durations.csv")
    d["lo"] = np.floor(2 * d.t) / 2
    d["hi"] = (d.lo + 0.5).where(d.lo < 4)
    return d


@pytest.fixture(scope="module")
def frail() -> pd.DataFrame:
    return pd.read_csv(FIX / "ldv_margins_frailty.csv")


@pytest.fixture(scope="module")
def fits(data, frail):
    out = {}
    for name in ("exponential", "weibull", "weibull, time", "gompertz"):
        out[name] = sp.survreg(
            "t ~ x + C(f) + C(g)",
            data,
            event="died",
            dist=name.split(",")[0],
            metric="aft" if "time" in name else "ph",
        )
    for name in ("loglogistic", "lognormal", "ggamma"):
        out[name] = sp.survreg("t ~ x + C(f) + C(g)", data, event="died", dist=name)
    for name in ("gamma", "invgaussian"):
        out[name] = sp.survreg(
            "t ~ x + C(f)", frail, event="died", frailty=name, metric="ph"
        )
    for dist in ("weibull", "gompertz", "lognormal", "ggamma"):
        out["interval " + dist] = sp.stintreg(
            "lo + hi ~ x + C(f)", data, dist=dist, metric="ph" if dist in PH else None
        )
    return out


def _cells():
    text = (FIX / "survreg_margins_Stata.csv").read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        _, model, predict, what, term, est, se = line.split("|")
        if not term.startswith("0b."):
            cell = (what, term, float(est), float(se))
            out.setdefault((model, predict), []).append(cell)
    return out


CELLS = _cells()


def test_the_reference_covers_every_model() -> None:
    assert len({m for m, _ in CELLS}) == 13
    assert sum(len(v) for v in CELLS.values()) == 158


@pytest.mark.parametrize("model,predict", sorted(CELLS))
def test_margins_match_streg(data, frail, fits, model, predict) -> None:
    fit = fits[model]
    frame = frail if model in ("gamma", "invgaussian") else data
    for what, term, est, se in CELLS[model, predict]:
        if what in ("pred", "at"):
            at = {"x": [0, 1]} if what == "at" else {}
            table = sp.margins_at(fit, data=frame, at=at, predict=predict)
            row = table.iloc[int(term[0]) - 1 if what == "at" else 0]
            got = row["margin"]
        else:
            row = sp.margins(
                fit,
                data=frame,
                variables=[term.split(".")[-1]],
                predict=predict,
                method="mem" if what == "mem" else "ame",
            ).iloc[0]
            got = row["dy/dx"]
        # stintreg stops 3e-8 from the maximum: the score of the lognormal
        # likelihood written in scipy is 2e-5 at its estimates, 1e-10 at ours
        rel = 1e-7 if model.startswith("interval") else 2e-8
        assert got == pytest.approx(est, rel=rel), (what, term)
        # 5e-6: Stata's numerical derivatives; ours is the delta method to
        # 2e-7 (test_w5_causes_parity.py)
        assert row["se"] == pytest.approx(se, rel=5e-6), (what, term)


@pytest.mark.parametrize("name", ["weibull, time", "loglogistic", "lognormal"])
def test_log_time_slope_is_the_aft_coefficient(data, fits, name) -> None:
    fit = fits[name]
    row = sp.margins(fit, data, variables=["x"], predict="median lntime").iloc[0]
    assert row["dy/dx"] == pytest.approx(fit.params["x"], rel=1e-10)
    assert row["se"] == pytest.approx(fit.std_errors["x"], rel=1e-9)
