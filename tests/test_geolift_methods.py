"""``sp.geolift`` and ``sp.synth``: every ``method=`` spelling is the fit of the
function behind it, and what ``sp.geolift`` cannot do it refuses.

The functions behind the names are compared with R and Stata in
``tests/reference_parity``; equality here extends those comparisons to the names.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.synth.bsts import bsts_synth

pytestmark = pytest.mark.filterwarnings("ignore")
START = 14


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    units, periods = 10, 20
    f = np.cumsum(rng.normal(size=(periods, 2)), axis=0)
    load = rng.uniform(0, 1, (units, 2))
    y = 10 + f @ load.T + rng.normal(0, 0.2, (periods, units))
    y[START:, 0] += 2
    d = pd.DataFrame(
        {
            "unit": np.repeat([f"u{i}" for i in range(units)], periods),
            "t": np.tile(np.arange(periods), units),
            "y": y.T.ravel(),
        }
    )
    d["x"] = np.repeat(load[:, 0], periods) + rng.normal(0, 0.01, len(d))
    d["y2"] = 2 * d["y"] + rng.normal(size=len(d))
    d["d"] = ((d.unit == "u0") & (d.t >= START)).astype(int)
    return d


# name -> arguments that fix the seed or that the method cannot do without
METHODS = {
    "classic": {},
    "classic_adh": {},
    "penalized": {},
    "demeaned": {},
    "detrended": {},
    "elastic_net": {"l1_penalty": 0.5},
    "augmented": {},
    "factor": {},
    "staggered": {},
    "mc": {"seed": 1},
    "multi_outcome": {"outcomes": ["y", "y2"]},
    "multi": {"outcomes": ["y", "y2"]},
    "scpi": {"seed": 1, "sims": 20},
    "prediction_interval": {"seed": 1, "sims": 20},
    "bayesian": {"seed": 1, "n_iter": 300, "n_warmup": 100},
    "bsts": {"seed": 1},
    "causal_impact": {"seed": 1},
    "penscm": {},
    "abadie_lhour": {},
    "fdid": {},
    "rcm": {},
    "hcw": {},
    "regression_control": {},
    "sparse": {},
}


def _same(a, b):
    assert np.isfinite(a.estimate)
    np.testing.assert_allclose(b.estimate, a.estimate, rtol=1e-11)
    if a.se is not None and np.isfinite(a.se):
        np.testing.assert_allclose(b.se, a.se, rtol=1e-9)


@pytest.mark.parametrize("method", sorted(METHODS))
def test_geolift_of_one_market_is_sp_synth(panel, method):
    extra = METHODS[method]
    treat = {"treatment": "d"} if method == "staggered" else {}
    fit = sp.synth(
        panel,
        outcome="y",
        unit="unit",
        time="t",
        treated_unit="u0",
        treatment_time=START,
        method=method,
        placebo=False,
        **treat,
        **extra,
    )
    lift = sp.geolift(
        panel,
        outcome="y",
        geo="unit",
        time="t",
        treated_geos=["u0"],
        treatment_time=START,
        method=method,
        placebo=False,
        **extra,
    )
    _same(fit, lift)


W = dict(unit="unit", time="t", treated_unit="u0", treatment_time=START)


@pytest.mark.parametrize("name", ["multi_outcome", "multi"])
def test_synth_multi_outcome_is_multi_outcome_synth(panel, name):
    direct = sp.multi_outcome_synth(panel, outcomes=["y", "y2"], placebo=False, **W)
    via = sp.synth(
        panel, outcome="y", method=name, outcomes=["y", "y2"], placebo=False, **W
    )
    _same(direct, via)


def test_synth_staggered_is_staggered_synth(panel):
    direct = sp.staggered_synth(panel, "y", "unit", "t", "d", placebo=False)
    via = sp.synth(
        panel, outcome="y", method="staggered", treatment="d", placebo=False, **W
    )
    _same(direct, via)


def test_synth_causal_impact_is_the_bsts_fit(panel):
    direct = bsts_synth(panel, outcome="y", seed=1, **W)
    for name in ("bsts", "causal_impact"):
        _same(direct, sp.synth(panel, outcome="y", method=name, seed=1, **W))


def test_synth_y_is_outcome(panel):
    a = sp.synth(panel, outcome="y", placebo=False, **W)
    b = sp.synth(panel, y="y", placebo=False, **W)
    assert a.estimate == b.estimate


@pytest.mark.parametrize("agg", ["mean", "sum"])
def test_covariates_of_several_markets_follow_the_aggregation(panel, agg):
    """The covariate of the treated unit is the mean (sum) over its markets,
    exactly like the outcome. The columns used to be dropped, so any
    ``covariates=`` ended in a KeyError."""
    two = panel[panel.unit.isin(["u0", "u1"])]
    unit = two.groupby("t", as_index=False)[["y", "x"]].agg(agg).assign(unit="T")
    hand = pd.concat([panel[~panel.unit.isin(["u0", "u1"])], unit])
    w = {**W, "treated_unit": "T"}
    want = sp.synth(
        hand, outcome="y", method="augmented", covariates=["x"], placebo=False, **w
    )
    got = sp.geolift(
        panel,
        outcome="y",
        geo="unit",
        time="t",
        treated_geos=["u0", "u1"],
        treatment_time=START,
        method="augmented",
        covariates=["x"],
        agg=agg,
        placebo=False,
    )
    _same(want, got)


GEO = dict(
    outcome="y", geo="unit", time="t", treated_geos=["u0", "u1"], treatment_time=START
)


def test_a_treated_market_with_a_gap_is_refused(panel):
    """The sum over the markets that happen to be present fell in that week,
    which reads as an effect."""
    gap = panel.copy()
    gap.loc[(gap.unit == "u1") & (gap.t == 16), "y"] = np.nan
    with pytest.raises(DataInsufficient, match="u1"):
        sp.geolift(gap, placebo=False, **GEO)
    with pytest.raises(DataInsufficient, match="u1"):
        sp.geolift(gap.dropna(), placebo=False, agg="sum", **GEO)


def test_a_gap_in_one_market_of_another_column_is_refused(panel):
    """A second outcome summed over one market instead of two fell by half; a
    covariate recorded in some periods only, for all markets, is fine."""
    hole = (panel.unit == "u1") & (panel.t == 16)
    gap = panel.assign(y2=panel.y2.mask(hole))
    with pytest.raises(DataInsufficient, match="'y2'"):
        sp.geolift(
            gap, method="multi", outcomes=["y", "y2"], agg="sum", placebo=False, **GEO
        )
    some = panel.assign(x=panel.x.where(panel.t.isin([2, 5])))
    how = dict(method="classic", covariates=["x"], placebo=False, **GEO)
    assert np.isfinite(sp.geolift(some, **how).estimate)
    some.loc[(some.unit == "u1") & (some.t == 5), "x"] = np.nan
    with pytest.raises(DataInsufficient, match="'x'"):
        sp.geolift(some, **how)


def test_a_second_treatment_column_is_refused(panel):
    with pytest.raises(MethodIncompatibility, match="treatment"):
        sp.geolift(panel, method="staggered", treatment="d", placebo=False, **GEO)


@pytest.mark.parametrize("method", ["discos", "distributional", " DiSCos "])
def test_the_distributional_method_is_refused(panel, method):
    """One aggregated value per market and period is not a distribution."""
    with pytest.raises(MethodIncompatibility, match="individual outcomes") as err:
        sp.geolift(panel, method=method, **GEO)
    assert "sp.discos" in err.value.alternative_functions
    named = [
        m for m in ("classic", "augmented", "sdid") if m in err.value.recovery_hint
    ]
    assert len(named) == 3


def test_methods_of_the_hint_recover_what_the_distributional_one_missed():
    """Half the donors share the path of the treated market and half run it
    backwards until the start, so their quantiles over time are equal. The
    effect is 2; the refused method returned 5.02 here."""
    rng = np.random.default_rng(0)
    t = np.arange(30)
    along, back = 10 + 0.2 * np.minimum(t, 19), 10 + 0.2 * np.maximum(19 - t, 0)
    y = np.array([along if i % 2 == 0 else back for i in range(12)])
    y = y + np.array([rng.normal(0, 0.05, 30) for _ in range(12)])
    y[0, 20:] += 2
    d = pd.DataFrame(
        {
            "unit": np.repeat([f"m{i:02d}" for i in range(12)], 30),
            "t": np.tile(t, 12),
            "y": y.ravel(),
        }
    )
    w = dict(outcome="y", geo="unit", time="t", treated_geos="m00", treatment_time=20)
    for method in ("classic", "augmented", "sdid"):
        assert sp.geolift(d, method=method, **w).estimate == pytest.approx(2, abs=0.1)
    k = dict(outcome="y", unit="unit", time="t", treated_unit="m00", treatment_time=20)
    fallback = sp.synth(d, method="discos", placebo=False, **k)
    assert fallback.estimate > 4


def test_a_text_covariate_is_refused(panel):
    d = panel.assign(kind="a")
    with pytest.raises(MethodIncompatibility, match="kind"):
        sp.geolift(d, method="augmented", covariates=["kind"], placebo=False, **GEO)


@pytest.mark.parametrize("method", ["augmented", "factor", "staggered", "classic"])
def test_numeric_market_ids(panel, method):
    """The aggregate used to be labelled with a text among the numbers, which
    the methods that sort the ids cannot compare."""
    extra = {} if method == "staggered" else {"covariates": ["x"]}
    fits = []
    for ids in (panel["unit"], panel["unit"].str[1:].astype(int)):
        d = panel.assign(unit=ids)
        treated = sorted(ids.unique())[:2]
        w = {**GEO, "treated_geos": treated}
        fits.append(sp.geolift(d, method=method, placebo=False, **extra, **w))
    np.testing.assert_allclose(fits[1].estimate, fits[0].estimate, rtol=1e-9)
    assert fits[1].model_info["treated_geos"] == [0, 1]


def test_time_placebo_of_some_dates_is_part_of_the_full_table(panel):
    full = sp.synth_time_placebo(panel, "y", **W).set_index("placebo_time")
    some = sp.synth_time_placebo(panel, "y", n_placebo_times=4, **W)
    some = some.set_index("placebo_time")
    assert len(some) == 4 < len(full)
    pd.testing.assert_frame_equal(some, full.loc[some.index])


def test_scest_ls_is_ols(panel):
    a = sp.scest(panel, "y", w_constr="ols", **W)
    b = sp.scest(panel, "y", w_constr="ls", **W)
    np.testing.assert_array_equal(a["weights"], b["weights"])


@pytest.mark.parametrize("name", ["lasso_lambda", "ridge_lambda"])
def test_scest_and_scpi_say_that_a_penalty_is_not_used(panel, name):
    """The constraint is a bound on the norm (``Q=``), not a penalty."""
    kind = name.split("_")[0]
    for fn, extra in ((sp.scest, {}), (sp.scpi, {"sims": 10, "seed": 1})):
        plain = fn(panel, "y", w_constr=kind, **W, **extra)
        with pytest.warns(DeprecationWarning, match=name):
            given = fn(panel, "y", w_constr=kind, **W, **extra, **{name: 3.0})
        get = (lambda r: r["weights"]) if fn is sp.scest else (lambda r: r.estimate)
        np.testing.assert_array_equal(get(given), get(plain))
