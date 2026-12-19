"""``sp.causal_kalman`` and ``sp.assimilative_causal`` against R (T2).

The filter is the local-level state-space model with a known, batch-specific
observation variance,

    theta_t = theta_{t-1} + w_t,  w_t ~ N(0, Q),
    y_t     = theta_t + e_t,      e_t ~ N(0, se_t^2),

so it has two independent R references, run as black boxes on the same
bytes (``_fixtures/causal_kalman_stream.csv`` and
``causal_kalman_batches.csv``, written by
``_generate_causal_kalman_data.py``; reference numbers by
``_generate_causal_kalman_R.R``):

* ``dlm::dlmFilter`` 1.1.6.1, prior ``m0, C0`` on ``theta_0``;
* ``KFAS::KFS`` 1.6.0, which states its prior on ``theta_1``, so it is
  given ``a1 = m0`` and ``P1 = C0 + Q``.

Compared at every step: the filtered mean, the filtered standard deviation,
both interval limits (normal quantile of ``alpha``) and the one-step
forecast of the batch estimate (``estimate - innovation``). Eight
configurations vary the prior, the process variance and ``alpha`` over
three streams, one of which has a batch 100 times more precise than its
neighbours.

``sp.assimilative_causal`` is checked end to end: the per-batch estimator is
``sp.regress('y ~ d + x')`` on twelve batches, the reference is ``lm`` on
each batch followed by the same two filters.

Tolerance 1e-9 relative (observed at most 2e-12, against ``dlm``, whose
square-root filter rounds differently; against ``KFAS`` 2e-13).

Not covered: the ``ess`` column is StatsPAI's own diagnostic (median
observation variance over the posterior variance); it is pinned here as
that identity on the reference variance, not as a reference output. The
``backend='particle'`` route is Monte Carlo and has no fixed reference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "causal_kalman_R.json").read_text(encoding="utf-8"))
STREAM = pd.read_csv(_FIX / "causal_kalman_stream.csv", float_precision="round_trip")
BATCHES = pd.read_csv(_FIX / "causal_kalman_batches.csv", float_precision="round_trip")

# 1e-9: closed-form recursions on both sides; the observed gap (2e-12 at
# most, on the stream with a prior variance of 100) is rounding in dlm's
# singular-value filter.
RTOL = 1e-9
SIDES = ("dlm", "kfas")


def _check(res, case, side):
    ref = case[side]
    y = np.asarray(case["estimate"], dtype=float)
    np.testing.assert_allclose(res.posterior_mean, ref["mean"], rtol=RTOL, atol=0)
    np.testing.assert_allclose(res.posterior_sd, np.sqrt(ref["var"]), rtol=RTOL, atol=0)
    np.testing.assert_allclose(
        res.posterior_ci[:, 0], ref["ci_lower"], rtol=RTOL, atol=1e-12
    )
    np.testing.assert_allclose(
        res.posterior_ci[:, 1], ref["ci_upper"], rtol=RTOL, atol=1e-12
    )
    # the one-step forecast of y_t is the previous filtered mean
    np.testing.assert_allclose(
        y - res.innovations, ref["forecast"], rtol=RTOL, atol=1e-12
    )
    assert res.final_mean == pytest.approx(ref["mean"][-1], rel=RTOL)
    assert res.final_sd == pytest.approx(np.sqrt(ref["var"][-1]), rel=RTOL)
    assert res.final_ci[0] == pytest.approx(ref["ci_lower"][-1], rel=RTOL, abs=1e-12)
    assert res.final_ci[1] == pytest.approx(ref["ci_upper"][-1], rel=RTOL, abs=1e-12)


def test_fixture_versions_and_size():
    assert REF["dlm"] == "1.1.6.1" and REF["KFAS"] == "1.6.0"
    assert len(REF["cases"]) == 8 and len(REF["pipeline"]) == 2


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("case", REF["cases"], ids=[c["name"] for c in REF["cases"]])
def test_causal_kalman_equals_r_filter(case, side):
    d = STREAM[STREAM["case"] == case["case"]].sort_values("t")
    # the R side read the same file: its copy of the stream is these bytes
    assert d["estimate"].tolist() == case["estimate"]
    assert d["se"].tolist() == case["se"]
    res = sp.causal_kalman(
        d["estimate"].to_numpy(),
        d["se"].to_numpy(),
        prior_mean=case["prior_mean"],
        prior_var=case["prior_var"],
        process_var=case["process_var"],
        alpha=case["alpha"],
    )
    _check(res, case, side)
    # ess is defined from the posterior variance; pin the definition
    np.testing.assert_allclose(
        res.ess,
        np.median(d["se"].to_numpy() ** 2) / np.asarray(case[side]["var"]),
        rtol=RTOL,
    )


def _ols_d(df):
    fit = sp.regress("y ~ d + x", data=df)
    return float(fit.params["d"]), float(fit.std_errors["d"])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "case", REF["pipeline"], ids=[c["name"] for c in REF["pipeline"]]
)
def test_assimilative_causal_equals_lm_then_r_filter(case, side):
    batches = [g for _, g in BATCHES.groupby("batch", sort=True)]
    res = sp.assimilative_causal(
        batches,
        _ols_d,
        prior_mean=case["prior_mean"],
        prior_var=case["prior_var"],
        process_var=case["process_var"],
        alpha=case["alpha"],
    )
    _check(res, case, side)
    # the batch estimates themselves are lm's coefficient and classical SE
    got = np.array([_ols_d(g) for g in batches])
    np.testing.assert_allclose(got[:, 0], case["estimate"], rtol=RTOL)
    np.testing.assert_allclose(got[:, 1], case["se"], rtol=RTOL)


def test_static_filter_with_flat_prior_is_the_inverse_variance_mean():
    """With Q = 0 the posterior precision is the prior's plus the sum of
    the batch precisions (a closed form, independent of either package)."""
    d = STREAM[STREAM["case"] == "static"].sort_values("t")
    y, s = d["estimate"].to_numpy(), d["se"].to_numpy()
    res = sp.causal_kalman(y, s, prior_mean=0.3, prior_var=4.0)
    prec = 1 / 4.0 + np.cumsum(1 / s**2)
    mean = (0.3 / 4.0 + np.cumsum(y / s**2)) / prec
    np.testing.assert_allclose(res.posterior_mean, mean, rtol=1e-12)
    np.testing.assert_allclose(res.posterior_sd, prec**-0.5, rtol=1e-12)
