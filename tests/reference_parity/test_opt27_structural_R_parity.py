"""Options of ``sp.blp`` and of the production-function estimators.

``sigma0``, ``optimizer`` and ``n_starts`` are checked at the numbers of R
``BLPestimatoR`` (``side_s3_blp_R.json``): every search has to end there.
``firm_id`` and ``count`` are checked against ``sp.blp_instruments``, which
``test_blp_instruments_R_parity.py`` compares with R ``hdm``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
RC = json.loads((FIX / "side_s3_blp_R.json").read_text(encoding="utf-8"))["rc"]


@pytest.mark.parametrize(
    "option",
    [
        dict(sigma0=[3.0], n_starts=1),
        dict(sigma0={"x1": 0.05}, n_starts=1),
        dict(n_starts=7),
        dict(optimizer="nelder-mead", maxiter=2000),
        dict(tol_inner=1e-14, maxiter=1000),
    ],
    ids=str,
)
def test_every_search_ends_at_blpestimator(option):
    d = pd.read_csv(FIX / "blp_pyblp_data.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.blp(
            d,
            shares="share",
            prices="price",
            x_linear=["x1"],
            x_random=["x1"],
            instruments=["w1", "w2", "gh_x1", "gh_w1"],
            n_draws=100,
            seed=7,
            gmm_steps=1,
            tol_outer=1e-10,
            **option,
        )
    for ours, ref in (
        (fit.linear_params, RC["theta_lin"]),
        (fit.nonlinear_params, [RC["theta_rc"]]),
        (fit.se_linear, RC["se_lin"]),
        (fit.se_nonlinear, [RC["se_rc"]]),
        (fit.gmm_objective / len(d), RC["minimum"]),
    ):
        np.testing.assert_allclose(np.asarray(ours, float), ref, rtol=1e-6)


def _logit(d, **kw):
    return sp.blp(
        d,
        shares="share",
        prices="price",
        x_linear=["x1", "x2"],
        x_random=[],
        **kw,
    )


def test_firm_id_builds_the_instruments_compared_with_hdm():
    d = pd.read_csv(FIX / "berry_logit_data.csv")
    z = sp.blp_instruments(d, ["x1", "x2"], firm_id="firm")
    full = pd.concat([d, z], axis=1)
    default = _logit(d, firm_id="firm")
    explicit = _logit(full, instruments=list(z.columns))
    np.testing.assert_allclose(
        default.linear_params, explicit.linear_params, rtol=1e-10
    )
    np.testing.assert_allclose(default.se_linear, explicit.se_linear, rtol=1e-10)
    pooled = _logit(d)
    assert not np.allclose(pooled.linear_params, default.linear_params, rtol=1e-6)


def test_count_false_leaves_out_the_counts_only():
    d = pd.read_csv(FIX / "blp_instruments.csv")
    kw = dict(market_id="cdid", firm_id="firm", nest="nest")
    full = sp.blp_instruments(d, ["hp", "size"], **kw)
    part = sp.blp_instruments(d, ["hp", "size"], count=False, **kw)
    keep = [c for c in full if not c.endswith("_count")]
    assert len(keep) == len(full.columns) - 3
    pd.testing.assert_frame_equal(part, full[keep])


@pytest.mark.parametrize("method", ["op", "lp", "acf"])
def test_panel_labels_carry_no_information(method):
    """Text firm names, a shuffled row order and a shifted calendar give the
    estimate of the sorted integer panel."""
    d = pd.read_csv(FIX / "prodest_panel.csv")
    names = {"op": "lninv", "lp": "m", "acf": "m"}
    kw = dict(method=method, proxy=names[method], polynomial_degree=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = sp.prod_fn(d, **kw)
        other = d.sample(frac=1, random_state=3).assign(
            firm=lambda f: "f" + f["id"].astype(str), when=lambda f: f["year"] + 1990
        )
        got = sp.prod_fn(
            other.drop(columns=["id", "year"]), panel_id="firm", time="when", **kw
        )
    a, b = pd.Series(base.coef), pd.Series(got.coef)
    np.testing.assert_allclose(b, a[b.index], rtol=1e-7)


def test_firm_bootstrap_reproduces_the_spread_of_resampled_fits():
    """``boot_reps``: the standard error is the standard deviation of the
    estimate over panels of firms drawn with replacement, a firm drawn twice
    entering as two firms. Two independent sets of 150 draws; the ratio of
    two such standard deviations is within 0.75 to 1.33 with probability
    0.999."""
    d = pd.read_csv(FIX / "prodest_panel.csv")
    kw = dict(proxy="m", polynomial_degree=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.levpet(d, boot_reps=150, seed=1, **kw)
        rng = np.random.default_rng(99)
        rows = {k: g for k, g in d.groupby("id")}
        ids = np.array(list(rows))
        draws = []
        for _ in range(150):
            pick = rng.choice(ids, len(ids))
            sample = pd.concat([rows[k].assign(id=i) for i, k in enumerate(pick)])
            draws.append(sp.levpet(sample, **kw).coef["l"])
    assert 0.75 < fit.std_errors["l"] / np.std(draws, ddof=1) < 1.33
