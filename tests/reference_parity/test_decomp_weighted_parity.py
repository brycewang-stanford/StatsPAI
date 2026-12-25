"""sp.ffl_decompose and sp.dfl_decompose with weights, against R ddecompose.

The R packages read the sum of the weights as a number of observations, so
their numbers depend on the scale of the weights. Three scales are compared.
Reference: ``_fixtures/_generate_decomp_weighted_R.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.decomposition._common import weighted_quantile_hmisc

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "decomp_weighted_R.json").read_text(encoding="utf-8"))
X = ["education", "experience", "tenure"]
FFL = {
    "gap": "observed",
    "composition": "composition",
    "structure": "structure",
    "spec_error": "specification",
    "reweight_error": "reweighting",
}
DFL = {k: FFL[k] for k in ("gap", "composition", "structure")}


@pytest.fixture(scope="module")
def cps():
    d = pd.read_csv(FIX / "decomp_cps.csv")
    w = 0.5 + (np.arange(len(d)) % 7) / 6
    return d.assign(mean_one=w / w.mean(), share=w / w.sum())


def _ffl(d, weights, reference=1, **kw):
    kw = {"stat": "quantile", "quantile_convention": "rifreg", **kw}
    return sp.ffl_decompose(
        d,
        "log_wage",
        "female",
        X,
        weights=weights,
        reference=reference,
        trim=0.0,
        inference="none",
        **kw,
    )


def _dfl(d, weights, reference=1, **kw):
    return sp.dfl_decompose(
        d,
        "log_wage",
        "female",
        X,
        weights=weights,
        reference=reference,
        trim=0.0,
        inference="none",
        stat_convention="hmisc",
        **kw,
    )


@pytest.mark.parametrize("scale", [0.1, 1, 10])
@pytest.mark.parametrize("reference, tag", [(1, "ref0"), (0, "ref1")])
@pytest.mark.parametrize("q", [10, 50, 90])
def test_weighted_ffl_matches_ob_decompose(cps, q, reference, tag, scale):
    d = cps.assign(w=cps.mean_one * scale)
    r = _ffl(d, "w", reference, tau=q / 100)
    ref = R[f"ffl_q{q}_{tag}_{scale:g}"]
    for ours, theirs in FFL.items():
        # The logit is iterated in both programs: 1e-10 absolute in the terms
        # that are differences of nearly equal products.
        assert getattr(r, ours) == pytest.approx(-ref[theirs], rel=1e-8, abs=1e-9)


@pytest.mark.parametrize("scale", [0.1, 1, 10])
@pytest.mark.parametrize("reference, tag", [(1, "ref0"), (0, "ref1")])
@pytest.mark.parametrize(
    "stat, key, tau",
    [
        ("variance", "variance", 0.5),
        ("quantile", "q10", 0.1),
        ("quantile", "q50", 0.5),
        ("quantile", "q90", 0.9),
    ],
)
def test_weighted_dfl_matches_dfl_decompose(cps, stat, key, tau, reference, tag, scale):
    d = cps.assign(w=cps.mean_one * scale)
    r = _dfl(d, "w", reference, stat=stat, tau=tau)
    ref = R[f"dfl_{key}_{tag}_{scale:g}"]
    for ours, theirs in DFL.items():
        assert getattr(r, ours) == pytest.approx(-ref[theirs], rel=1e-8, abs=1e-9)


@pytest.mark.parametrize("convention", ["rifhdreg", "rifreg", "dineq"])
@pytest.mark.parametrize("stat", ["quantile", "iqr"])
def test_ffl_weights_given_as_shares(cps, stat, convention):
    """ob_decompose itself returns a gap of 207.8 log points for such weights
    at the 10th percentile, where the answer is 0.46."""
    kw = dict(stat=stat, tau=0.1, quantile_convention=convention)
    with pytest.warns(UserWarning, match="rescaled to average one"):
        got = _ffl(cps, "share", **kw)
    want = _ffl(cps, "mean_one", **kw)
    for k in FFL:
        assert getattr(got, k) == pytest.approx(getattr(want, k), rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("stat", ["quantile", "iqr", "variance", "std", "log_var"])
def test_dfl_weights_given_as_shares(cps, stat):
    """The variance divided by sum(w) - 1 < 0 and the standard deviation was
    NaN."""
    with pytest.warns(UserWarning, match="rescaled to average one"):
        got = _dfl(cps, "share", stat=stat)
    want = _dfl(cps, "mean_one", stat=stat)
    for k in DFL:
        assert getattr(got, k) == pytest.approx(getattr(want, k), rel=1e-8, abs=1e-10)


def test_quantile_at_an_observation_is_that_observation():
    """Interpolating between two equal order statistics returned the value up
    to rounding, and ``y <= q`` then missed the observation itself."""
    rng = np.random.default_rng(0)
    y = np.sort(rng.normal(size=50))
    w = rng.uniform(5, 50, size=50)  # sum(w) >> n: nearly always one row
    cum = np.cumsum(w)
    hits = 0
    for p in np.linspace(0.02, 0.98, 97):
        pos = 1 + (cum[-1] - 1) * p
        lo, hi = np.searchsorted(cum, [np.floor(pos), np.floor(pos) + 1])
        if lo == hi:
            hits += 1
            assert weighted_quantile_hmisc(y, p, w=w) == y[lo]
    assert hits > 80
