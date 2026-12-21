"""``sp.disparity_decompose`` against R ``causal.decomp`` 0.2.0.

Fixtures (``_fixtures/``): ``dec22_disparity.csv`` from
``_generate_dec22_disparity_data.py``; ``dec22_disparity_R.json`` from
``_generate_dec22_disparity_R.R`` (causal.decomp run as a black box);
``dec22_disparity_py.json`` from ``_generate_dec22_disparity_seed_py.py``.
Two specifications: covariates ``c1, c2`` (A) and in addition the
intermediate confounder ``s`` in the outcome model (B).

* ``method="pocr"`` (default) is deterministic and is compared with
  ``pocr()`` at 1e-9 (T2; observed 4e-15).
* ``method="smi"`` uses one random draw of the mediator per unit. Its
  initial disparity is deterministic and is compared at 1e-9 (observed
  2e-15). The remaining disparity is compared by seed replication (T3),
  with the design written into the R generator before it was run on this
  dataset: 2,000 seeds per side spaced 1e5 apart; TOST at 5% that the
  seed means differ by less than 0.1 times the sampling SE (the SD of the
  remaining disparity over causal.decomp's own bootstrap, 1,000 draws);
  the ratio of the seed-to-seed SDs within [0.9, 1/0.9]. Observed: mean
  difference 0.009 sampling SE, upper TOST bound 0.044 and 0.046 sampling SE in
  both specifications, SD ratio 1.011. Equivalence, not identity: the two
  sides draw different random numbers.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(_FIX / "dec22_disparity.csv")
REF = json.loads((_FIX / "dec22_disparity_R.json").read_text(encoding="utf-8"))
PY = json.loads((_FIX / "dec22_disparity_py.json").read_text(encoding="utf-8"))
SPECS = {"A": None, "B": ["s"]}
Z_TOST = 1.6448536269514722  # one-sided 5%


def _fit(spec, **kw):
    return sp.disparity_decompose(
        DATA,
        y="y",
        group="g",
        mediator="m",
        covariates=["c1", "c2"],
        intermediates=SPECS[spec],
        **kw,
    )


def test_fixture_provenance_and_registered_design():
    assert REF["meta"]["causal.decomp"] == "0.2.0"
    t3 = REF["meta"]["t3"]
    assert t3["K"] == 2000 and t3["delta_sampling_se"] == 0.1
    assert t3["sd_ratio_bounds"] == pytest.approx([0.9, 1 / 0.9])
    assert PY["meta"]["K"] == t3["K"]
    for spec in SPECS:
        assert len(REF[spec]["smi_remaining_by_seed"]) == t3["K"]
        assert len(PY[spec]["smi_remaining_by_seed"]) == t3["K"]


@pytest.mark.parametrize("spec", sorted(SPECS))
def test_pocr_matches_causal_decomp(spec):
    res = _fit(spec)
    assert res.method == "pocr"
    ref = REF[spec]["pocr"]
    for got, key in (
        (res.total_disparity, "initial"),
        (res.disparity_remaining, "remaining"),
        (res.disparity_reduction, "reduction"),
    ):
        assert got == pytest.approx(ref[key], rel=1e-9, abs=1e-12), key


@pytest.mark.parametrize("spec", sorted(SPECS))
def test_smi_initial_disparity_matches_causal_decomp(spec):
    res = _fit(spec, method="smi", seed=1)
    assert res.total_disparity == pytest.approx(REF[spec]["smi_initial"], rel=1e-9)
    # identity of the three pieces
    assert res.total_disparity == pytest.approx(
        res.disparity_reduction + res.disparity_remaining, abs=1e-12
    )


def test_seed_fixture_is_reproduced_by_the_current_code():
    seeds = [1000 + 100000 * k for k in (0, 1, 1999)]
    for spec in SPECS:
        got = [_fit(spec, method="smi", seed=s).disparity_remaining for s in seeds]
        stored = [PY[spec]["smi_remaining_by_seed"][k] for k in (0, 1, 1999)]
        np.testing.assert_allclose(got, stored, rtol=1e-12)


@pytest.mark.parametrize("spec", sorted(SPECS))
@pytest.mark.parametrize("critical", ["normal", "welch_t"])
def test_smi_remaining_is_equivalent_to_causal_decomp(spec, critical):
    r = np.asarray(REF[spec]["smi_remaining_by_seed"], dtype=float)
    p = np.asarray(PY[spec]["smi_remaining_by_seed"], dtype=float)
    delta = REF["meta"]["t3"]["delta_sampling_se"] * REF[spec]["smi_sampling_se"]
    vr, vp = r.var(ddof=1) / r.size, p.var(ddof=1) / p.size
    se = np.sqrt(vr + vp)
    if critical == "normal":
        crit = Z_TOST
    else:
        df = (vr + vp) ** 2 / (vr**2 / (r.size - 1) + vp**2 / (p.size - 1))
        crit = float(stats.t.ppf(0.95, df))
    diff = p.mean() - r.mean()
    assert abs(diff) + crit * se < delta
    lo, hi = REF["meta"]["t3"]["sd_ratio_bounds"]
    assert lo <= p.std(ddof=1) / r.std(ddof=1) <= hi


def test_smi_expectation_is_the_closed_form():
    """With linear models the expected smi remaining disparity is the
    outcome model at the covariate means with the reference group's mean
    mediator, minus the reference group's intercept. The 2,000 StatsPAI
    seeds average to it within 4 Monte Carlo SEs."""
    d = DATA.copy()
    for c in ("c1", "c2"):
        d[c] = d[c] - d[c].mean()
    X = np.column_stack([np.ones(len(d)), d.g, d.m, d.g * d.m, d.c1, d.c2])
    b = np.linalg.lstsq(X, d.y, rcond=None)[0]
    Xm = np.column_stack([np.ones(len(d)), d.g, d.c1, d.c2])
    a = np.linalg.lstsq(Xm, d.m, rcond=None)[0]
    g0 = d.g == 0
    X0 = np.column_stack([np.ones(g0.sum()), d.c1[g0], d.c2[g0]])
    i0 = np.linalg.lstsq(X0, d.y[g0], rcond=None)[0][0]
    expected = b[0] + b[1] + (b[2] + b[3]) * a[0] - i0
    p = np.asarray(PY["A"]["smi_remaining_by_seed"], dtype=float)
    assert abs(p.mean() - expected) < 4 * p.std(ddof=1) / np.sqrt(p.size)
