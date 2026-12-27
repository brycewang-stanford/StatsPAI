"""Options of the threshold, smooth-transition and regime-switching models that
no comparison had used, against tsDyn and ``nls`` of R
(``_fixtures/_generate_opt27_ts_nonlinear.R``, run as black boxes).

The threshold variable ``z`` is another series, rounded to one decimal: at a
threshold several observations are tied.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_ts_nonlinear.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "opt27_ts_data.csv")
#: a pair that is cointegrated with coefficient one, and a third column between
W = pd.DataFrame({"a": D.y1.cumsum() + D.y2, "other": D.q, "b": D.y1.cumsum()})


def close(a, b, rtol=1e-9, atol=0.0):
    a, b = (np.asarray(v, dtype=float).ravel() for v in (a, b))
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


# -- threshold autoregression --------------------------------------------------
@pytest.mark.parametrize(
    "key, y, kw",
    [
        ("d1", "y1", dict(p1=2, p2=1, delay=1, trim=0.1)),
        ("d2", "y1", dict(p1=2, p2=1, delay=2, trim=0.1)),
        ("d1_trim20", "y2", dict(p1=1, p2=2, delay=1, trim=0.2)),
        ("d1_w", "w", dict(p1=2, p2=1, delay=1, trim=0.1)),
    ],
)
def test_tar_on_another_series_with_ties_matches_setar(key, y, kw):
    ref = R["setar"][key]
    fit = sp.tar(y, data=D, threshold_var="z", method="cls", **kw)
    assert fit.threshold == ref["th"]
    close(fit.params, ref["b"])
    close(sum(fit.rss.values()), ref["ssr"])
    # the series itself in place of its name; with the first five periods of y
    # missing, z is cut to the same periods
    same = sp.tar(D[y], threshold_var=D["z"].to_numpy(), method="cls", **kw)
    close(same.params, ref["b"])


# -- smooth transition ----------------------------------------------------------
STAR = {"lstar": 2, "estar": 1}


@pytest.mark.parametrize("model", sorted(STAR))
def test_star_on_another_series_matches_nls(model):
    ref = R["star"][model]
    fit = sp.star("st", STAR[model], 1, model, data=D, threshold_var="z")
    close([fit.ssr, fit.log_likelihood], [ref["ssr"], ref["ll"]], 1e-11)
    # nls stops at a relative offset of 1e-7
    close(fit.params, ref["b"], 1e-6)
    close(fit.std_errors, ref["se"], 1e-6)


@pytest.mark.parametrize("model", sorted(STAR))
def test_star_search_settings_lead_to_the_same_minimum(model):
    kw = dict(data=D, threshold_var="z")
    fit = sp.star("st", STAR[model], 1, model, **kw)
    for more in (dict(trim=0.25), dict(trim=(0.05, 0.8)), dict(start=(6.0, -0.3))):
        other = sp.star("st", STAR[model], 1, model, **more, **kw)
        close(other.params, fit.params, 1e-9)


def test_stvar_columns_and_search_settings():
    """The estimates are compared with Stata and sstvars in
    test_nonlinear_ts_parity.py; here the columns are picked from a wider frame
    and the search starts elsewhere."""
    N = pd.read_csv(FIX / "nonlinear_ts_data.csv")
    pair = N[["sv_a", "sv_b"]].dropna()
    fit = sp.stvar(pair, lags=1, threshold_var="sv_b")
    wide = pair.assign(other=np.arange(len(pair)) ** 1.5)[["other", "sv_a", "sv_b"]]
    start = (float(fit.params["gamma"]) * 1.5, float(fit.params["c"]) + 0.2)
    for more in (dict(), dict(trim=0.25), dict(start=start)):
        one = sp.stvar(wide, ["sv_a", "sv_b"], lags=1, threshold_var="sv_b", **more)
        close(one.params, fit.params, 1e-7)
        close(one.std_errors, fit.std_errors, 1e-7)


# -- threshold vector autoregression ---------------------------------------------
@pytest.mark.parametrize("lags, key", [(1, "const"), (2, "lag2")])
def test_tvar_grid_is_tvar_at_each_value(lags, key):
    grid, ref = R["tvar"]["grid"], R["tvar"][key]
    kw = dict(lags=lags, threshold_var="z", trim=0.1)
    fit = sp.tvar(D, ["y1", "y2"], grid=grid, **kw)
    ssr = [r["ssr"] for r in ref]
    close(fit.grid["ssr"], ssr)
    best = ref[int(np.argmin(ssr))]
    assert fit.threshold == grid[int(np.argmin(ssr))]
    for regime, side in (("low", "Bdown"), ("high", "Bup")):
        ours = np.vstack([fit.coefs[regime][c] for c in ("y1", "y2")])
        close(ours, best[side])
    # m points between the quantiles: the same as giving those points
    z = D["z"].to_numpy()[lags - 1 : -1]
    points = np.linspace(*np.quantile(z, [0.1, 0.9]), 7)
    many = sp.tvar(D, ["y1", "y2"], grid=7, **kw)
    close(many.grid["threshold"], points)
    close(many.ssr, sp.tvar(D, ["y1", "y2"], grid=points, **kw).ssr)


# -- threshold cointegration -------------------------------------------------------
@pytest.mark.parametrize("key, lags, trim", [("l1", 1, 0.1), ("l2", 2, 0.15)])
def test_tvecm_test_of_two_columns_matches_hstest(key, lags, trim):
    kw = dict(lags=lags, beta=1.0, trim=trim, n_grid=None, reps=0)
    res = sp.tvecm_test(W, ["a", "b"], **kw)
    close(res.statistic, R["hs"][key])


def test_tvecm_of_two_columns_and_its_threshold_grid():
    ref = R["tvecm"]
    kw = dict(lags=2, beta=1.0, criterion="ssr", trim=0.1)
    fit = sp.tvecm(W, ["a", "b"], **kw)
    close(fit.ssr, ref["ssr"])
    close(fit.thresholds, ref["th"], 1e-8)
    close(fit.coefs["low"].T, ref["Bdown"], 1e-8)
    close(fit.coefs["high"].T, ref["Bup"], 1e-8)
    # the second pass tries every observed value near the best grid point
    for n_grid in (150, 2000):
        close(sp.tvecm(W, ["a", "b"], n_grid=n_grid, **kw).ssr, fit.ssr, 1e-12)


# -- Markov switching ----------------------------------------------------------------
def _linear(cols) -> float:
    y, X = D["st"].to_numpy(), np.column_stack(cols)
    s2 = np.mean((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2)
    return -0.5 * len(y) * (np.log(2 * np.pi * s2) + 1)


@pytest.mark.parametrize(
    "kw, cols",
    [
        (dict(x="x1", switch="y2"), ["one", "x1", "y2"]),
        (dict(x="x1", switch="y2", constant=False), ["x1", "y2"]),
        (dict(states=3, null_states=1), ["one"]),
    ],
)
def test_mswitch_lrtest_is_the_gap_between_two_compared_fits(kw, cols):
    """``sp.mswitch`` with these arguments is compared with Stata in
    test_mswitch_parity.py and test_option_values_ts_Stata_parity.py."""
    res = sp.mswitch_lrtest("st", data=D, reps=1, seed=1, **kw)
    alt = sp.mswitch(
        "st", data=D, seed=1, **{k: v for k, v in kw.items() if k != "null_states"}
    )
    null = _linear([np.ones(len(D)) if c == "one" else D[c] for c in cols])
    close(res.statistic, 2 * (alt.log_likelihood - null), 1e-8)


def test_mswitch_stopping_rule_and_starting_values():
    kw = dict(x="x1", data=D, switch="y2", seed=1)
    fit = sp.mswitch("st", **kw)
    for more in (
        dict(maxiter=2000, tol=1e-13),
        dict(maxiter=100, tol=1e-6),
        dict(starts=1, start_params=[fit.theta.to_numpy() * 1.01]),
    ):
        close(sp.mswitch("st", **more, **kw).theta, fit.theta, 1e-8)
    kw = dict(data=D, x="x1", switch="y2", reps=1, seed=1)
    loose = sp.mswitch_lrtest("st", maxiter=100, tol=1e-6, **kw)
    tight = sp.mswitch_lrtest("st", maxiter=2000, tol=1e-12, **kw)
    close(loose.statistic, tight.statistic, 1e-9)


def test_hmm_starts_and_stopping_rule():
    kinds = (
        dict(),
        dict(n_starts=5, seed=7),
        dict(tol=1e-13, maxiter=20000),
        # Newton steps end the search, whatever the EM iterations left
        dict(maxiter=2, n_starts=2),
    )
    fits = [sp.hmm("st", 2, data=D, **kw) for kw in kinds]
    for f in fits[1:]:
        assert f.converged
        close(f.log_likelihood, fits[0].log_likelihood, 1e-12)
        close(f.params, fits[0].params, 1e-6)
