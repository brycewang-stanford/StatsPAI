"""``sp.did_multiplegt_stat(exact_match=False)`` vs Stata and known truth.

Fixture ``dcdh_stat_dr.csv`` (250 units x 4 periods, continuous treatment, no
missing rows) with the numbers of Stata ``did_multiplegt_stat`` (SSC, version
1 of 2024-01-29) in ``dcdh_stat_dr_Stata.csv``; both generators sit beside
them.

* WAS: estimates and standard errors are compared as they are.
* AS: Stata divides the sum of the switchers' slopes by the number of
  switchers and stayers. The test multiplies our period AS by the share of
  switchers before comparing, and :func:`test_constant_slope` shows which of
  the two returns a known slope. Stata's AS standard error is built around
  that rescaled number and is not compared; ours is checked by simulation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_SPECS = {
    "base": {},
    "order2": {"order": 2},
    "order1234": {"order": (1, 2, 3, 2)},
    "up": {"switchers": "up"},
    "down": {"switchers": "down"},
    "noextra": {"extrapolate": False},
}
# Stata stores the generated variables in single precision (6e-8 relative)
# and stops its logits at a 1e-7 criterion.
_ATOL = 2e-7


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_csv(_FIX / "dcdh_stat_dr.csv")


@pytest.fixture(scope="module")
def stata() -> pd.DataFrame:
    ref = pd.read_csv(_FIX / "dcdh_stat_dr_Stata.csv", na_values=["."])
    return ref.dropna()


def _ours(panel: pd.DataFrame, spec: str, stat: str) -> pd.DataFrame:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # switchers left out
        res = sp.did_multiplegt_stat(
            panel, "y", "g", "t", "d", placebo=1, exact_match=False, **_SPECS[spec]
        )
    det = res.detail
    lag = int(stat.startswith("Placebo"))
    det = det[(det.estimator == stat.split("_")[-1]) & (det.placebo == lag)].copy()
    det["row"] = det["period"].fillna(1).astype(int)  # pooled 1, then periods 2-4
    return det.set_index("row")


@pytest.mark.parametrize("stat", ["WAS", "Placebo_1_WAS"])
@pytest.mark.parametrize("spec", list(_SPECS))
def test_was_matches_stata(panel, stata, spec, stat) -> None:
    ref = stata[(stata.spec == spec) & (stata.stat == stat)].set_index("row")
    det = _ours(panel, spec, stat).loc[ref.index]
    np.testing.assert_allclose(det.estimate, ref.estimate, rtol=0, atol=_ATOL)
    np.testing.assert_allclose(det.se, ref.se, rtol=0, atol=_ATOL)
    np.testing.assert_array_equal(det.n_switchers, ref.switchers)
    np.testing.assert_array_equal(det.n_stayers, ref.stayers)


@pytest.mark.parametrize("stat", ["AS", "Placebo_1_AS"])
@pytest.mark.parametrize("spec", list(_SPECS))
def test_as_is_stata_over_the_switcher_share(panel, stata, spec, stat) -> None:
    ref = stata[(stata.spec == spec) & (stata.stat == stat)].set_index("row")
    det = _ours(panel, spec, stat).loc[ref.index]
    share = det.n_switchers / (det.n_switchers + det.n_stayers)
    per = det.index > 1
    np.testing.assert_allclose(
        (det.estimate * share)[per], ref.estimate[per], rtol=0, atol=_ATOL
    )
    # periods are pooled with weights switchers / units in the period's
    # population: the panel less the switchers excluded by switchers=, or the
    # units used under noextrapolation
    step = panel.pivot(index="g", columns="t", values="d").diff(axis=1)
    out = {"up": (step < 0).sum(), "down": (step > 0).sum()}.get(spec, 0 * step.sum())
    pop = 250 - out.reindex(det.index[per])
    if spec == "noextra":
        pop = (det.n_switchers + det.n_stayers)[per]
    pooled = np.average(
        (det.estimate * share)[per], weights=(det.n_switchers[per] / pop)
    )
    assert pooled == pytest.approx(ref.estimate[1], abs=_ATOL)


def _draw(rng, n: int, slope: float) -> pd.DataFrame:
    """Two periods, switching and outcome trend both depend on D_1."""
    d1 = rng.uniform(0, 3, n)
    move = rng.random(n) < 1 / (1 + np.exp(1.0 - 0.6 * d1))
    sign = np.where(rng.random(n) < 1 / (1 + np.exp(d1 - 1.5)), 1.0, -1.0)
    d2 = d1 + move * sign * rng.uniform(0.5, 1.5, n)
    y1 = slope * d1 + rng.normal(size=n)
    y2 = y1 + 0.4 * d1 + slope * (d2 - d1) + rng.normal(size=n) * 0.6
    g = np.arange(n)
    return pd.DataFrame(
        {
            "g": np.r_[g, g],
            "t": np.repeat([1, 2], n),
            "d": np.r_[d1, d2],
            "y": np.r_[y1, y2],
        }
    )


def test_constant_slope() -> None:
    """Noise-free outcome with slope 2: AS and WAS both return 2, while the
    AS divided by switchers and stayers would return 2 x share."""
    rng = np.random.default_rng(5)
    df = _draw(rng, 400, 2.0)
    wide_d = df.pivot(index="g", columns="t", values="d")
    y2 = 0.4 * wide_d[1] + 2.0 * wide_d[2]
    df.loc[df.t == 1, "y"] = 2.0 * wide_d[1].to_numpy()
    df.loc[df.t == 2, "y"] = y2.to_numpy()
    res = sp.did_multiplegt_stat(df, "y", "g", "t", "d", exact_match=False)
    agg = res.detail[res.detail.level == "aggregate"].set_index("estimator")
    np.testing.assert_allclose(agg.estimate, 2.0, rtol=1e-10)
    share = agg.n_switchers / (agg.n_switchers + agg.n_stayers)
    assert float(share.max()) < 0.6


def test_sample_scale_removes_the_unused_units(panel) -> None:
    """Placebo standard errors: the panel scale multiplies them by units in
    the panel / units used; the estimates do not move."""
    kw = dict(placebo=1, exact_match=False)
    a = sp.did_multiplegt_stat(panel, "y", "g", "t", "d", **kw).detail
    b = sp.did_multiplegt_stat(
        panel, "y", "g", "t", "d", se_scale="sample", **kw
    ).detail
    np.testing.assert_allclose(a.estimate, b.estimate, rtol=1e-13)
    per = (a.level == "period") & a.se.notna()
    used = a.n_switchers + a.n_stayers
    # the variance has the divisor n - 1 with n the units used and the panel
    dof = np.sqrt((1 - 1 / 250) / (1 - 1 / used[per]))
    np.testing.assert_allclose((a.se / b.se)[per], 250 / used[per] * dof, rtol=1e-10)


def test_sample_scale_placebo_se_matches_sampling_spread() -> None:
    """Discrete treatment, 15 % of rows missing, 60 samples: the 'sample'
    standard errors are within 30 % of the spread of the placebo estimates
    (Monte Carlo error 9 %), the 'panel' ones at least 40 % above it."""
    rng = np.random.default_rng(3)
    n, T = 200, 4
    est, se = [], {"sample": [], "panel": []}
    for _ in range(60):
        D = np.empty((n, T))
        D[:, 0] = rng.integers(0, 2, n)
        for t in range(1, T):
            move = rng.random(n) < 0.35
            D[:, t] = np.where(move, 1 - D[:, t - 1], D[:, t - 1])
        Y = 1.5 * D + rng.normal(size=(n, T))
        df = pd.DataFrame(
            {
                "g": np.repeat(np.arange(n), T),
                "t": np.tile(np.arange(T), n),
                "d": D.ravel(),
                "y": Y.ravel(),
            }
        )
        df = df[rng.random(len(df)) > 0.15]
        for scale in se:
            det = sp.did_multiplegt_stat(
                df, "y", "g", "t", "d", estimator="was", placebo=1, se_scale=scale
            ).detail
            row = det[(det.placebo == 1) & (det.level == "aggregate")].iloc[0]
            se[scale].append(row.se)
        est.append(row.estimate)
    spread = np.std(est, ddof=1)
    assert np.mean(se["sample"]) / spread == pytest.approx(1.0, abs=0.30)
    assert np.mean(se["panel"]) / spread > 1.4


def test_separation_and_orders_are_refused() -> None:
    df = _draw(np.random.default_rng(0), 100, 1.0)
    with pytest.raises(sp.MethodIncompatibility, match="order must be"):
        sp.did_multiplegt_stat(
            df, "y", "g", "t", "d", exact_match=False, order=(1, 2, 3)
        )
    with pytest.raises(sp.MethodIncompatibility, match="se_scale must be"):
        sp.did_multiplegt_stat(df, "y", "g", "t", "d", se_scale="unit")
    # switch exactly when D_1 > 1.5: no stayer is comparable
    d1 = df.loc[df.t == 1, "d"].to_numpy()
    df.loc[df.t == 2, "d"] = d1 + (d1 > 1.5)
    with pytest.raises(sp.IdentificationFailure, match="separates"):
        sp.did_multiplegt_stat(df, "y", "g", "t", "d", exact_match=False)
    with pytest.raises(sp.DataInsufficient, match="stayers in a period"):
        sp.did_multiplegt_stat(
            df[
                df.g.isin(df.g[df.t == 1][d1 < 1.5][:3])
                | df.g.isin(df.g[df.t == 1][d1 > 1.5])
            ],
            "y",
            "g",
            "t",
            "d",
            exact_match=False,
            order=4,
        )


def test_no_stayers_and_rare_stayers() -> None:
    df = _draw(np.random.default_rng(0), 100, 1.0)
    d1 = df.loc[df.t == 1, "d"].to_numpy()
    movers = df.copy()
    movers.loc[movers.t == 2, "d"] = d1 + 1
    with pytest.raises(sp.DataInsufficient, match="no period has switchers"):
        sp.did_multiplegt_stat(movers, "y", "g", "t", "d", exact_match=False)
    # staying is rare at high D_1: the fitted probability falls below 0.01
    stay = (d1 < 1.0) | (d1 == d1.max())
    movers.loc[movers.t == 2, "d"] = np.where(stay, d1, d1 + 1)
    with pytest.warns(sp.AssumptionWarning, match="probability of staying"):
        sp.did_multiplegt_stat(movers, "y", "g", "t", "d", exact_match=False)


def test_standard_errors_cover() -> None:
    """200 samples of 400 units, true slope 1.5: the mean standard error is
    within 15 % of the standard deviation of the estimates (Monte Carlo error
    of a standard deviation over 200 draws: 5 %) and 95 % intervals cover
    within four binomial standard errors (6 points)."""
    rng = np.random.default_rng(11)
    out = []
    for _ in range(200):
        res = sp.did_multiplegt_stat(
            _draw(rng, 400, 1.5), "y", "g", "t", "d", exact_match=False
        )
        agg = res.detail[res.detail.level == "aggregate"]
        out.append(np.r_[agg.estimate.to_numpy(), agg.se.to_numpy()])
    est, se = np.array(out)[:, :2], np.array(out)[:, 2:]
    np.testing.assert_allclose(se.mean(0) / est.std(0, ddof=1), 1.0, atol=0.15)
    cover = (np.abs(est - 1.5) <= 1.96 * se).mean(0)
    np.testing.assert_allclose(cover, 0.95, atol=0.06)
