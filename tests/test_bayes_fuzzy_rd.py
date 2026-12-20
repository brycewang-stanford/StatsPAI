"""Tests for ``sp.bayes_fuzzy_rd`` — Bayesian fuzzy RD via ratio posterior."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.bayes import BayesianCausalResult, bayes_fuzzy_rd

pymc = pytest.importorskip(
    "pymc",
    reason="PyMC is an optional dependency; skip Bayesian tests if missing.",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _fuzzy_rd_dgp(n, pt_treated=0.8, pt_control=0.1, true_late=2.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    side = (x >= 0).astype(int)
    p = np.where(side == 1, pt_treated, pt_control)
    D = rng.binomial(1, p).astype(float)
    Y = 0.5 + 1.0 * x + true_late * D + rng.normal(0, 0.4, n)
    return pd.DataFrame({"y": Y, "d": D, "x": x})


@pytest.fixture
def partial_compliance_data():
    return _fuzzy_rd_dgp(800, pt_treated=0.8, pt_control=0.1, true_late=2.0, seed=301)


@pytest.fixture
def full_compliance_data():
    return _fuzzy_rd_dgp(600, pt_treated=1.0, pt_control=0.0, true_late=2.0, seed=302)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def test_bayes_fuzzy_rd_returns_result(partial_compliance_data):
    r = bayes_fuzzy_rd(
        partial_compliance_data,
        y="y",
        treat="d",
        running="x",
        cutoff=0.0,
        bandwidth=0.5,
        draws=300,
        tune=300,
        chains=2,
        progressbar=False,
    )
    assert isinstance(r, BayesianCausalResult)
    assert r.estimand == "LATE"
    assert "fuzzy RD" in r.method


def test_bayes_fuzzy_rd_top_level_export():
    assert inspect.unwrap(sp.bayes_fuzzy_rd) is inspect.unwrap(bayes_fuzzy_rd)


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_bayes_fuzzy_rd_partial_compliance_recovers_late(partial_compliance_data):
    r = bayes_fuzzy_rd(
        partial_compliance_data,
        y="y",
        treat="d",
        running="x",
        cutoff=0.0,
        bandwidth=0.5,
        draws=500,
        tune=500,
        chains=2,
        progressbar=False,
        random_state=17,
    )
    assert r.hdi_lower < 2.0 < r.hdi_upper, (
        f"True LATE=2.0 not covered by 95% HDI "
        f"[{r.hdi_lower:.3f}, {r.hdi_upper:.3f}] "
        f"(mean {r.posterior_mean:.3f})"
    )


def test_bayes_fuzzy_rd_full_compliance_equiv_sharp(full_compliance_data):
    """Under full compliance the fuzzy LATE should concentrate near
    the sharp RD jump."""
    r = bayes_fuzzy_rd(
        full_compliance_data,
        y="y",
        treat="d",
        running="x",
        cutoff=0.0,
        bandwidth=0.5,
        draws=500,
        tune=500,
        chains=2,
        progressbar=False,
        random_state=18,
    )
    # Full compliance => first-stage jump ≈ 1 => LATE ≈ ITT_Y
    assert abs(r.posterior_mean - 2.0) < 0.5, (
        f"Full-compliance fuzzy LATE mean {r.posterior_mean:.3f} "
        "diverges too far from sharp truth 2.0"
    )


# ---------------------------------------------------------------------------
# Bandwidth / validation
# ---------------------------------------------------------------------------


def test_bayes_fuzzy_rd_bandwidth_shrinks_sample(partial_compliance_data):
    wide = bayes_fuzzy_rd(
        partial_compliance_data,
        y="y",
        treat="d",
        running="x",
        cutoff=0.0,
        bandwidth=1.0,
        draws=200,
        tune=200,
        chains=2,
        progressbar=False,
    )
    narrow = bayes_fuzzy_rd(
        partial_compliance_data,
        y="y",
        treat="d",
        running="x",
        cutoff=0.0,
        bandwidth=0.3,
        draws=200,
        tune=200,
        chains=2,
        progressbar=False,
    )
    assert narrow.n_obs < wide.n_obs


def test_bayes_fuzzy_rd_first_stage_reported(partial_compliance_data):
    r = bayes_fuzzy_rd(
        partial_compliance_data,
        y="y",
        treat="d",
        running="x",
        cutoff=0.0,
        bandwidth=0.5,
        draws=300,
        tune=300,
        chains=2,
        progressbar=False,
    )
    assert "first_stage_mean" in r.model_info
    # First-stage jump with 80/10 compliance should be ≈ 0.7
    assert 0.4 < r.model_info["first_stage_mean"] < 1.0


def test_bayes_fuzzy_rd_non_binary_treat_raises(partial_compliance_data):
    df = partial_compliance_data.copy()
    df["d"] = df["d"] * 2.0
    with pytest.raises(ValueError, match="binary"):
        bayes_fuzzy_rd(
            df,
            y="y",
            treat="d",
            running="x",
            cutoff=0.0,
            bandwidth=0.5,
            draws=50,
            tune=50,
            chains=1,
            progressbar=False,
        )


# ---------------------------------------------------------------------------
# The two reduced-form errors are jointly normal (correctness fix, 1.39)
# ---------------------------------------------------------------------------


def test_bayes_fuzzy_rd_posterior_sd_uses_the_error_covariance():
    """Known asymptotics for the ratio of two jumps.

    With weak priors the posterior sd of ``itt_Y / itt_D`` is the delta
    method sd of the Wald ratio, which has a covariance term:
    ``sqrt(v_Y - 2 LATE c_YD + LATE^2 v_D) / |itt_D|``. Modelling the two
    equations with independent errors drops ``c_YD``; in this design
    (positive effect, positive selection) that overstates the sd by about
    a quarter, which is what ``bayes_fuzzy_rd`` returned before 1.39.
    """
    rng = np.random.default_rng(12)
    n = 1500
    x = rng.uniform(-1, 1, size=n)
    side = (x >= 0).astype(float)
    u = rng.normal(size=n)
    d = ((0.2 + 0.6 * side + 0.25 * u) > 0.5).astype(float)
    eps = 0.8 * u + 0.6 * rng.normal(size=n)
    df = pd.DataFrame({"y": 0.5 * x + 1.0 * d + eps, "d": d, "x": x})
    r = bayes_fuzzy_rd(
        df,
        y="y",
        treat="d",
        running="x",
        cutoff=0.0,
        bandwidth=1.0,
        poly=1,
        draws=1000,
        tune=1000,
        chains=2,
        random_state=4,
    )
    W = np.column_stack([np.ones(n), side, x, x * side])
    xtx_inv = np.linalg.inv(W.T @ W)
    by, bd = xtx_inv @ W.T @ df["y"].to_numpy(), xtx_inv @ W.T @ d
    ey, ed = df["y"].to_numpy() - W @ by, d - W @ bd
    scale = xtx_inv[1, 1] / (n - 4)
    v_y, v_d, c_yd = ey @ ey * scale, ed @ ed * scale, ey @ ed * scale
    late = by[1] / bd[1]
    sd_joint = np.sqrt(v_y - 2 * late * c_yd + late**2 * v_d) / abs(bd[1])
    sd_indep = np.sqrt(v_y + late**2 * v_d) / abs(bd[1])
    assert sd_indep / sd_joint > 1.15  # the design separates the two
    assert r.posterior_median == pytest.approx(late, abs=0.3 * sd_joint)
    assert r.posterior_sd / sd_joint == pytest.approx(1.0, abs=0.12)


# ---------------------------------------------------------------------------
# regularize_late: the optional prior on the ratio
# ---------------------------------------------------------------------------


def test_regularized_posterior_is_the_default_one_times_the_prior_on_the_ratio():
    """Importance weights N(late; prior_late) turn draws of the default
    posterior into draws of the regularised one. The first stage is weak
    enough for both signs of it to carry weight."""
    df = _fuzzy_rd_dgp(240, pt_treated=0.5, pt_control=0.38, seed=7)
    kw = dict(y="y", treat="d", running="x", bandwidth=1.0, tune=1000, chains=2)
    plain = bayes_fuzzy_rd(df, draws=10000, random_state=1, **kw)
    reg = bayes_fuzzy_rd(
        df,
        draws=4000,
        random_state=2,
        regularize_late=True,
        prior_late=(1.0, 1.5),
        **kw,
    )
    late = plain.trace.posterior["late"].values.ravel()
    first = plain.trace.posterior["itt_D"].values.ravel()
    w = np.exp(-0.5 * ((late - 1.0) / 1.5) ** 2)
    w /= w.sum()
    assert 0.02 < w[first < 0].sum() < 0.98
    size = 1 / (w**2).sum()
    for draws, name in ((late, "late"), (first, "itt_D"), (first < 0, "negative")):
        got = reg.trace.posterior["itt_D" if name != "late" else "late"].values
        got = got < 0 if name == "negative" else got
        mean = w @ draws
        sd = np.sqrt(w @ (draws - mean) ** 2)
        # at least one effective draw in 40 on either side
        bound = 4.5 * sd * np.sqrt(40 / size + 40 / got.size)
        assert bound < 0.6 * sd
        assert abs(got.mean() - mean) < bound, (name, got.mean(), mean)


@pytest.mark.parametrize("seed", [2, 6])
def test_regularized_chain_does_not_stay_at_the_wrong_sign(seed):
    """A chain used to keep the sign of the first stage it started with:
    these seeds reported a first stage near -0.02 on data where it is 0.6."""
    df = _fuzzy_rd_dgp(320, pt_treated=0.8, pt_control=0.15, true_late=1.2, seed=3)
    r = bayes_fuzzy_rd(
        df,
        y="y",
        treat="d",
        running="x",
        bandwidth=0.8,
        regularize_late=True,
        prior_late=(0.8, 0.3),
        prior_slope_sigma=0.7,
        prior_noise=0.2,
        draws=400,
        tune=600,
        chains=1,
        random_state=seed,
    )
    assert r.model_info["first_stage_mean"] > 0.3
