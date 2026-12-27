"""Options of the portfolio, tail-risk and event-study functions that no
comparison had used, against R (``_fixtures/_generate_opt27_ts_risk.R``:
quadprog, PerformanceAnalytics, evd and evir run as black boxes, and ``lm`` with
``predict`` for the abnormal returns) on ``opt27_ts_data.csv`` and
``event_study_returns.csv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_ts_risk.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "opt27_ts_data.csv")
X = D[["r1", "r2", "r3"]]
RET = pd.read_csv(FIX / "event_study_returns.csv")
EV = pd.DataFrame(R["events"])
WINDOW = dict(event_window=(-1, 2), estimation_window=(-120, -11))


def close(a, b, rtol=1e-9, atol=0.0):
    a, b = (np.asarray(v, dtype=float) for v in (a, b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def test_frontier_with_an_equality_and_a_budget_below_one():
    """The weights are of order 0.1; solve.QP itself is exact to about 1e-9."""
    f = R["frontier"]
    ours = sp.portfolio_frontier(
        X.assign(r4=D.y2 / 100, r5=D.y3 / 100),
        targets=f["targets"],
        budget=0.9,
        A_eq=[[1, 0, 2, 0, 1]],
        b_eq=[0.8],
        upper=0.5,
    )
    close(ours["weights"], [r["w"] for r in f["rows"]], rtol=0, atol=1e-8)
    close(ours["table"]["volatility"], [r["sd"] for r in f["rows"]], rtol=1e-9)


@pytest.mark.parametrize("full", [True, False])
def test_utility_with_part_of_the_budget_left_uninvested(full):
    u = R["utility"]
    for risk_aversion, w in zip(u["lambda"], u["full" if full else "part"]):
        ours = sp.portfolio_optimize(
            mean=u["mean"],
            cov=X.cov(),
            objective="max_utility",
            risk_aversion=risk_aversion,
            fully_invested=full,
        )
        close(ours.weights, w, rtol=0, atol=1e-8)
    # the last one leaves money aside only when it may
    assert (ours.weights.sum() < 0.5) is np.bool_(not full)


def test_equal_risk_budgets_are_risk_parity():
    kw = dict(cov=X.cov(), objective="risk_parity")
    even = sp.portfolio_optimize(risk_budgets=[1, 1, 1], **kw)
    close(even.weights, sp.portfolio_optimize(**kw).weights, rtol=1e-12)


@pytest.mark.parametrize("measure", ["var", "es"])
def test_normal_risk_from_given_moments(measure):
    m = R["moments"]
    ours = sp.portfolio_risk(
        m["w"], mean=m["mean"], cov=np.array(m["cov"]), measure=measure, alpha=0.01
    )
    close(ours["risk"], -m[measure], rtol=1e-12)


def test_clusters_of_low_values():
    c = R["clusters"]
    ours = sp.decluster(D.r1, c["u"], c["r"], tail="lower")
    close(np.sort(ours["maxima"]), np.sort(c["peaks"]), rtol=0, atol=1e-15)
    close(ours["n_exceed"] / ours["n_clusters"], c["index"], rtol=1e-14)


@pytest.mark.parametrize("p, var, es", R["gpd"]["risk"])
def test_tail_formula_inside_the_threshold(p, var, es):
    """evir reads the loss at any level; ``extrapolate=True`` does so too, and
    without it the function refuses. The fitted shape of the reference is a
    minimum found by function values, good to about 1e-7."""
    args = (D.r1, 1 - p, "gpd")
    with pytest.warns(UserWarning):
        ours = sp.value_at_risk(*args, threshold=-0.006, extrapolate=True)
    close([-ours.var, -ours.es], [var, es], rtol=1e-6)
    with pytest.raises(ValueError):
        sp.value_at_risk(*args, threshold=-0.006)


def test_point_process_of_the_lower_tail_is_that_of_minus_x():
    low = sp.pp_fit(D.r1, -0.006, tail="lower")
    up = sp.pp_fit(-D.r1, 0.006)
    for name in ("mu", "sigma", "xi", "loglik"):
        close(low[name], up[name], rtol=1e-12)
    close(low.vcov, up.vcov, rtol=1e-12)


# -- abnormal returns -------------------------------------------------------------
@pytest.mark.parametrize(
    "key, kw",
    [
        ("car_market", dict(market="mkt")),
        ("car_factor", dict(model="factor", factors=["mkt", "smb", "hml"])),
        ("car_mean", dict(model="mean_adjusted")),
    ],
)
def test_events_of_several_days(key, kw):
    """``event_end``: every event has a window of its own length."""
    out = sp.abnormal_returns(RET, EV, event_end="event_end", **WINDOW, **kw)
    ours = out.events.set_index("id").loc[EV["id"]]
    ref = np.array(R[key])
    close(ours[["car", "se", "pvalue"]], ref[:, :3], rtol=1e-11)
    assert list(ours["n_est"]) == list(ref[:, 3])
    assert list(ours["window_days"]) == list(ref[:, 4])


def test_names_of_the_columns_do_not_matter():
    names = dict(id="firm", date="day", ret="r", event_date="when")
    kw = dict(market="mkt", event_end="event_end", **WINDOW)
    a = sp.abnormal_returns(RET, EV, **kw)
    b = sp.abnormal_returns(
        RET.rename(columns=names), EV.rename(columns=names), **names, **kw
    )
    cols = ["car", "se", "pvalue", "n_est"]
    close(a.events[cols], b.events[cols], rtol=0)


def test_too_few_returns_drop_the_event():
    """``min_obs`` leaves the event out: the rest is the study without it."""
    first = np.sort(RET.loc[RET["id"] == "s01", "date"])[100:180]
    d = RET.copy()
    d.loc[(d["id"] == "s01") & d["date"].isin(first), "ret"] = np.nan
    kw = dict(market="mkt", **WINDOW)
    left = sp.abnormal_returns(d, EV, min_obs=20, **kw)
    n = left.events.set_index("id")["n_est"]
    assert n["s01"] == 30 and (n.drop("s01") >= 109).all()
    with pytest.warns(UserWarning):
        out = sp.abnormal_returns(d, EV, min_obs=31, **kw)
    without = sp.abnormal_returns(d, EV[EV["id"] != "s01"], **kw)
    assert "s01" not in set(out.events["id"])
    close(out.events["car"], without.events["car"], rtol=0)
    pd.testing.assert_frame_equal(out.tests, without.tests)
