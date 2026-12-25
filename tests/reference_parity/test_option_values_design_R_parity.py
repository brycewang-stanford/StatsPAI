"""Option values of the design, sensitivity and backtest functions against
senstrat 1.0.3 (``_fixtures/_generate_option_values_design_R.R``) and Stata 18
``power twomeans`` (``_generate_option_values_design_Stata.do``)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "option_values_design_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "option_values_design_Stata.csv", sep="|", encoding="utf-8")


@pytest.fixture(scope="module")
def sets():
    return pd.read_csv(FIX / "rosenbaum_mstat_data.csv")


# -- sensitivity ------------------------------------------------------------


@pytest.mark.parametrize("case", R["cases"], ids=lambda c: str(list(c.values())[:3]))
def test_taylor_and_separable_bounds(sets, case):
    d = sets[sets["design"] == case["design"]]
    for bound in ("separable", "taylor"):
        fit = sp.rosenbaum_mstat(
            d,
            "y",
            "z",
            "mset",
            gamma=case["gamma"],
            scale_quantile=case["lambda"],
            average="treated",
            bound=bound,
        )
        ours = fit.detail.iloc[0]
        p, deviate, statistic, mean, variance, _ = case[bound]
        assert ours["pvalue"] == pytest.approx(p, rel=1e-9)
        assert ours["deviate"] == pytest.approx(deviate, rel=1e-10)
        # the scores there are the ones here times a constant
        unit = statistic / ours["statistic"]
        assert ours["expectation"] * unit == pytest.approx(mean, rel=1e-10)
        assert ours["variance"] * unit**2 == pytest.approx(variance, rel=1e-10)


def test_informed_bound_uses_the_scores_asked_for(sets):
    """The complete analysis is compared with informedSen elsewhere: here the
    M-scores of R, taken as outcomes, must give the same bound."""
    d = sets[sets["design"] == "triples"].reset_index(drop=True)
    d["u"] = d["y"].to_numpy()[::-1]
    options = dict(treat="z", strata="mset", gamma=[1.2, 1.6])
    ours = sp.informed_sensitivity(
        d, "y", "u", inner=0.2, trim=2.5, scale_quantile=0.8, **options
    )
    scores = d.assign(**R["scores"])
    ref = sp.informed_sensitivity(scores, "y", "u", trim=np.inf, **options)
    assert ours.detail["feasible"].any()
    for c in ("pvalue", "deviate", "pvalue_uninformed"):
        np.testing.assert_allclose(ours.detail[c], ref.detail[c], rtol=1e-6)


# -- optimal_design -----------------------------------------------------------


@pytest.mark.parametrize("row", STATA.to_dict("records"), ids=lambda r: str(r["K1"]))
def test_detectable_effect(row):
    K = row["K1"] + row["K2"]
    if row["tag"] == "arms":
        size = dict(design="individual", n=3 * int(row["M"]), n_arms=3)
    else:
        size = dict(
            design="cluster",
            n_clusters=int(K),
            cluster_size=int(row["M"]),
            icc=row["rho"],
            prop_treat=row["K2"] / K,
        )
    fit = sp.optimal_design(
        sigma=row["sd"], power=row["power"], both_tails=True, **size
    )
    assert fit.mde == pytest.approx(row["delta"], rel=1e-10)


def test_cost_optimal_cluster_size():
    """The size chosen has the smallest cost of all sizes, at equal precision
    (clusters not rounded): cost K (C + c m) with K m = N deff(m)."""
    for big, small, icc in ((100, 3, 0.05), (40, 10, 0.2), (500, 1, 0.01)):
        m = np.arange(1, 2001)
        cost = (1 + (m - 1) * icc) / m * (big + small * m)
        fit = sp.optimal_design(
            "cluster", mde=0.2, icc=icc, cost_per_cluster=big, cost_per_unit=small
        )
        best = m[np.argmin(cost)]
        # the continuous optimum is rounded: one unit off costs next to nothing
        assert abs(fit.cluster_size - best) <= 1
        assert cost[fit.cluster_size - 1] <= cost.min() * (1 + 1e-3)


def test_stratified_design_is_sized_by_the_residual_variance():
    # the strata enter through r2 only, as documented
    for r2 in (0.0, 0.3):
        a, b = (
            sp.optimal_design(design, mde=0.2, r2=r2)
            for design in ("stratified", "individual")
        )
        assert a.n_total == b.n_total


# -- adaptive experiments ---------------------------------------------------


def _history():
    rng = np.random.default_rng(4)
    n = 600
    p = np.column_stack([np.linspace(0.5, 0.2, n), np.full(n, 0.3)])
    p = np.column_stack([p, 1 - p.sum(axis=1)])
    arm = (rng.uniform(size=n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    return pd.DataFrame(
        {
            "y": np.array([0.0, 0.4, 0.1])[arm] + rng.normal(size=n),
            "arm": np.array(list("abc"))[arm],
            "p": p[np.arange(n), arm],
        }
    )


def test_contrasts_of_an_adaptive_experiment():
    d = _history()
    default = sp.adaptive_inference(d, "y", "arm", "p").contrasts
    given = sp.adaptive_inference(
        d, "y", "arm", "p", contrasts=[("a", "b"), ("c", "b"), ("c", "a")]
    ).contrasts
    number = [c for c in ("estimate", "std_error", "se") if c in given]
    assert len(number) == 2
    est, se = number
    ba, ca = default[est]  # against the first arm
    np.testing.assert_allclose(given[est], [-ba, ca - ba, ca], rtol=1e-12)
    np.testing.assert_allclose(
        given[se].iloc[[0, 2]], default[se].to_numpy(), rtol=1e-12
    )


def test_upper_confidence_bound_by_hand():
    d = _history()
    g = d.groupby("arm")["y"]
    for scale in (0.0, 1.0, 40.0):
        index = g.mean() + scale * np.sqrt(np.log(len(d)) / g.size())
        got = sp.bandit_allocate(
            d, "y", "arm", algorithm="ucb", sigma=1.0, ucb_scale=scale
        )
        assert got.idxmax() == index.idxmax() and got.max() == 1.0


# -- rolling value at risk ----------------------------------------------------


def test_rolling_l_moment_fits():
    """Each forecast is value_at_risk of the fit to the window before it."""
    rng = np.random.default_rng(2)
    x = 0.01 * rng.standard_t(5, size=130)
    out = sp.rolling_var(x, 120, 0.05, method="fit", dist="gld", fit_method="lmom")
    var = out["forecasts"]["var"]
    for i in (0, 9):
        fit = sp.fit_distribution(x[i : i + 120], "gld", method="lmom")
        assert np.asarray(var)[i] == pytest.approx(fit.ppf(0.05), rel=1e-9)
