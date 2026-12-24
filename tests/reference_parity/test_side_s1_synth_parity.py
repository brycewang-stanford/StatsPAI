"""Synthetic-control tools against Stata.

Fixture ``side_s1_synth_Stata.json`` from ``_generate_side_s1_synth.do``:

* ``sp.synth_loo`` and ``sp.synth_time_placebo`` against one ``synth`` run per
  refit (``synth2, loo placebo()`` calls it too, with one V for all refits).
  ``synth`` rounds the unit weights to three decimals and computes the series
  from them, so its numbers are ours after the same rounding.
* ``sp.scdata`` and ``sp.scpi`` against ``scdata`` and ``scpi`` 4.0.0 (the
  authors' Stata commands over their Python package).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.regression.quantile_regression import QuantReg

import statspai as sp
from statspai.synth import _scpi_solvers
from statspai.synth._core import solve_simplex_weights
from statspai.synth.scpi import _constraint_spec, scpi_inference

from ._side_s1_util import FIX, close, load

S = load("side_s1_synth_Stata.json")
KW = dict(outcome="y", unit="unit", time="time", treated_unit=1, treatment_time=15)


def _wide():
    d = pd.read_csv(FIX / "synth_rest_scm.csv")
    return d, d.pivot(index="time", columns="unit", values="y")


def _rmse(x):
    return float(np.sqrt(np.mean(x**2)))


def _refit(wide, last_pre, drop, key):
    """Our exact fit; Stata's from the same weights rounded as synth does."""
    pre = wide.loc[:last_pre]
    donors = [u for u in wide.columns if u not in (1, drop)]
    w = np.asarray(solve_simplex_weights(pre[1].to_numpy(), pre[donors].to_numpy()))
    close(w.round(3), np.array(S[f"{key}_w"], float)[:, 1], rtol=1e-12)
    ref = np.array(S[f"{key}_gap"], float)[:, 0]
    rounded = (wide[1] - wide[donors] @ w.round(3)).to_numpy()[: len(ref)]
    # synth keeps the series in single precision
    assert np.max(np.abs(rounded - ref)) < 5e-6
    return wide[1] - wide[donors] @ w


def test_synth_loo_matches_synth_up_to_its_rounding():
    d, wide = _wide()
    out = sp.synth_loo(d, **KW).set_index("dropped_unit")
    full = _refit(wide, 14, None, "full")
    gap = np.array(S["full_gap"], float)[:, 0]
    close([gap[14:].mean(), _rmse(gap[:14])], [S["synth2_att"], S["synth2_rmse"]])
    close(
        [full.loc[15:].mean(), _rmse(full.loc[:14])],
        [S["synth2_att"], S["synth2_rmse"]],
        rtol=1e-4,
    )
    assert len(out) == 9
    for unit in out.index:
        exact = _refit(wide, 14, unit, f"loo_{unit}")
        close(out.loc[unit, "att"], exact.loc[15:].mean(), rtol=1e-9)
        close(out.loc[unit, "pre_rmse"], _rmse(exact.loc[:14]), rtol=1e-9)


def test_synth_time_placebo_matches_synth_up_to_its_rounding():
    """Placebo dates 10 to 14, where the pre-period is as long as the donor
    pool and the weights are unique."""
    d, wide = _wide()
    out = sp.synth_time_placebo(d, **KW).set_index("placebo_time")["att"]
    for t in range(10, 15):
        exact = _refit(wide, t - 1, None, f"placebo_{t}")
        close(out[t], exact.loc[t:14].mean(), rtol=1e-9)


# --- scdata, scpi --------------------------------------------------------------

GER = dict(
    outcome="gdp",
    unit="country",
    time="year",
    treated_unit="West Germany",
    treatment_time=1991,
)


def _germany():
    return pd.read_csv(FIX / "did_synth_scpi_germany.csv")


def test_scdata_matches_scdata():
    out = sp.scdata(_germany(), **GER)
    for m in "ABP":
        ref = np.array(S[f"sc_{m}"], float)
        close(np.asarray(out[m]).reshape(ref.shape), ref, rtol=1e-12)


@pytest.fixture(scope="module", params=["simplex", "lasso", "ridge", "ols"])
def scpi_fit(request):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.scpi(_germany(), w_constr=request.param, sims=200, seed=1, **GER)
    return request.param, r.model_info


def test_scpi_matches_scpi(scpi_fit):
    """Weights, tuning parameter, in-sample moments and the mean of the
    out-of-sample error. Stata's weights come from a solver that stops at
    1e-8 (ridge: 4e-5 in the weights, on an objective this flat)."""
    name, info = scpi_fit

    def ref(key):
        return np.array(S[f"{name}_{key}"], float)

    rtol = {"simplex": 3e-6, "lasso": 1e-9, "ridge": 2e-3, "ols": 1e-6}[name]
    w = np.array(list(info["weights"].values()), float)
    w_ref = ref("w")[:, 0]
    assert np.max(np.abs(w - w_ref)) < rtol
    close(info["rho"], ref("rho")[0, 0], rtol=1e-6)
    if name in ("simplex", "ridge"):
        close(info["Q_star"], ref("Qstar")[0, 0], rtol=1e-9)
    for key, want in (
        ("u_mean", ref("u_mean")[:, 0]),
        ("u_var", ref("u_var")[0]),
        ("e_mean", ref("e_mean")[:, 0]),
    ):
        assert np.max(np.abs(np.asarray(info[key]) - want)) <= rtol * np.max(
            np.abs(want)
        ), key


_KINDS = {"qreg": "qreg", "gaussian": "subgaussian", "ls": "ls"}


def _stata_weights_inference(name, **kw):
    """Our inference step at Stata's weights and rho."""
    sc = sp.scdata(_germany(), **GER)
    a, b, p = (np.asarray(sc[k], float) for k in "ABP")
    w = np.array(S[f"{name}_w"], float)[:, 0]
    out = scpi_inference(
        a,
        b,
        p,
        w,
        _constraint_spec(a, b, name),
        sims=10,
        rng=np.random.default_rng(0),
        rho=S[f"{name}_rho"][0][0],
        e_quantiles="unrestricted",
        **kw,
    )
    keep = out["active_donors"]
    x = np.column_stack([b[:, keep], np.ones(len(b))])
    x_post = np.column_stack([p[:, keep], np.ones(len(p))])
    return out, x, x_post, a.ravel() - b @ w


def _stata_out_of_sample(name, kind):
    ref = np.array(S[f"{name}_CI_all_{kind}"], float)[:, :2]
    return ref - np.array(S[f"{name}_CI_in_sample"], float)[:, :2]


def _irls(x, y, tau):
    """The iterate Python's scpi, which Stata's command calls, stops at."""
    return QuantReg(y, x).fit(q=tau).params


@pytest.mark.parametrize("name", ["simplex", "lasso", "ridge", "ols"])
def test_scpi_unrestricted_quantiles_match_scpi_in_stata(name, monkeypatch):
    """``e_quantiles="unrestricted"``: all three out-of-sample bounds, with
    the quantile regressions stopped where Stata's stop."""
    monkeypatch.setattr(_scpi_solvers, "rq_fit", _irls)
    out = _stata_weights_inference(name)[0]
    for kind, key in _KINDS.items():
        close(out["e_bounds"][key], _stata_out_of_sample(name, kind), rtol=1e-6)


@pytest.mark.parametrize("name", ["simplex", "lasso", "ridge", "ols"])
def test_scpi_in_stata_stops_short_of_its_regression_quantiles(name):
    """Stata's bounds are those of an iteratively reweighted least-squares
    path that has not reached the minimum: its check loss is above ours for
    every quantile, which is the whole of the 1e-3 left between the bounds."""
    out, x, x_post, res = _stata_weights_inference(name)
    stata = _stata_out_of_sample(name, "qreg")

    def loss(coef, tau):
        e = res - x @ coef
        return np.sum(e * (tau - (e < 0)))

    for j, tau in enumerate((0.025, 0.975)):
        path, exact = _irls(x, res, tau), _scpi_solvers.rq_fit(x, res, tau)
        close(x_post @ path, stata[:, j], rtol=1e-6)
        close(x_post @ exact, out["e_bounds"]["qreg"][:, j], rtol=1e-9)
        assert loss(exact, tau) < loss(path, tau) * (1 - 1e-7)
        if len(x_post) > x.shape[1]:  # Stata's own coefficients, solved back
            own = np.linalg.lstsq(x_post, stata[:, j], rcond=None)[0]
            assert loss(exact, tau) < loss(own, tau) * (1 - 1e-7)
    assert np.max(np.abs(out["e_bounds"]["qreg"] / stata - 1)) < 2e-3


def test_scpi_with_unrestricted_quantiles_end_to_end(scpi_fit):
    """From the data, on the scale of the predicted outcome."""
    name, _ = scpi_fit
    r = sp.scpi(
        _germany(), w_constr=name, sims=10, seed=1, e_quantiles="unrestricted", **GER
    ).model_info
    assert r["e_quantiles"] == "unrestricted"
    level = np.max(np.abs(np.array(S[f"{name}_Y_post_fit"], float)))
    for kind, key in _KINDS.items():
        mine = r["bounds"][key] - r["bounds"]["insample"]
        gap = np.max(np.abs(mine - _stata_out_of_sample(name, kind)))
        assert gap < 2e-5 * level, kind


def test_scpi_simulated_part_is_near_stata(scpi_fit):
    """Each side has its own draws: a screen, not a comparison."""
    name, info = scpi_fit
    inside = np.array(S[f"{name}_CI_in_sample"], float)[:, :2]
    ours = np.asarray(info["CI"]["insample"])
    width = np.mean(inside[:, 1] - inside[:, 0])
    assert np.max(np.abs(ours - inside)) < 0.15 * width


def test_scpi_e_quantiles_is_checked():
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="e_quantiles"):
        sp.scpi(_germany(), e_quantiles="rq", **GER)
