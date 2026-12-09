"""Batch 6 (agent te): Firpo QTE analytic SE with a fitted logit, and
``sp.aipw(ps_covariates=)``.

MUS H5 -- ``sp.qte(method='firpo_qte', se='analytic')`` with controls
treated the fitted propensity score as known. The influence function now
stacks the logit score with the quantile equations. Stata ``ivqte,
variance`` is *not* the reference for the SE: its plug-in formula
(``as_var1`` in ``ivqte.ado`` 2.1.15) adds the first-stage term where the
efficient variance subtracts it. Evidence, Stata 18 MP, 200 replications
of ``ivqte y (d), continuous(x1) dummy(x2) quantile(0.25 0.5 0.75)
variance`` on the DGP of ``_qte_frame`` with n = 3,000 (seed 20261209):

    sampling SD of ivqte's own estimates   0.0787  0.0621  0.0786
    mean SE reported by ivqte              0.1291  0.1165  0.1304

so the calibration of the SE is checked against the Monte Carlo sampling
SD (known truth), not against ivqte.

MUS H11 -- ``teffects aipw (y x1 x2) (d z1 z2)`` gives the treatment model
its own covariates; ``sp.aipw(ps_covariates=)`` does the same. Reference
numbers below are Stata 18 MP ``teffects aipw`` on the data of
``_aipw_frame`` written with ``%.6f`` (``import delimited, asdouble``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# --------------------------------------------------------------------------
# H5: Firpo QTE analytic SE with an estimated logit propensity score
# --------------------------------------------------------------------------


def _qte_frame(n: int, rng: np.random.Generator, slope: float = 0.8) -> pd.DataFrame:
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.5, n).astype(float)
    p = 1.0 / (1.0 + np.exp(-(-0.2 + slope * x1 + 0.5 * x2)))
    d = rng.binomial(1, p)
    y = 1.5 * x1 + 0.5 * x2 + 0.5 * d + rng.normal(size=n)
    return pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})


def _firpo_fit(df, estimand="qte", trim=0.001, trim_method="clip"):
    """The sp.qte(controls=..., se='analytic') path through its primitives
    (sp.qte adds a 1,000-draw uniform band per call, too slow for a Monte
    Carlo in the default suite; test_qte_wiring pins the two together)."""
    from statspai.qte._firpo import (
        firpo_influence_logit,
        firpo_quantiles,
        logit_pscore,
        trim_pscore,
    )

    taus = np.array([0.25, 0.5, 0.75])
    X = df[["x1", "x2"]].to_numpy(float)
    D = df["d"].to_numpy(int)
    Y = df["y"].to_numpy(float)
    p_raw = logit_pscore(X, D, trim=None)
    p, keep, _, _ = trim_pscore(p_raw, trim, trim_method)
    q1, q0 = firpo_quantiles(Y[keep], D[keep], p, taus, estimand)
    p_used = p_raw.copy()
    p_used[keep] = p
    psi = firpo_influence_logit(Y, D, X, p_raw, p_used, keep, taus, q1, q0, estimand)
    return q1 - q0, psi.std(axis=0, ddof=1) / np.sqrt(len(Y))


def _mc(estimand, reps, n, seed, slope=0.8, **kw):
    rng = np.random.default_rng(seed)
    est, se = [], []
    for _ in range(reps):
        e, s = _firpo_fit(_qte_frame(n, rng, slope=slope), estimand, **kw)
        est.append(e)
        se.append(s)
    return np.std(est, axis=0, ddof=1), np.mean(se, axis=0)


@pytest.mark.parametrize("method", ["firpo_qte", "firpo_qtt"])
def test_qte_wiring(method):
    df = _qte_frame(1500, np.random.default_rng(21), slope=1.8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.qte(
            df,
            "y",
            "d",
            quantiles=[0.25, 0.5, 0.75],
            method=method,
            controls=["x1", "x2"],
            se="analytic",
            trim=0.05,
            trim_method="drop",
        )
    e, s = _firpo_fit(df, method[-3:], trim=0.05, trim_method="drop")
    np.testing.assert_allclose(r.effects, e, rtol=0, atol=1e-12)
    np.testing.assert_allclose(r.se, s, rtol=1e-12)


@pytest.mark.parametrize("estimand", ["qte", "qtt"])
def test_firpo_analytic_se_tracks_the_sampling_sd(estimand):
    # Known truth: the mean analytic SE estimates the sampling SD of the
    # estimator. With 300 replications the Monte Carlo SD itself has a
    # relative error of about 1 / sqrt(2 * 300) = 4.1%, so 15% is over
    # three of those. The known-score SE this replaces was 30-35% too large
    # on this DGP (0.104 / 0.094 / 0.105 against 0.078 / 0.064 / 0.081 for
    # the QTE at n = 3,000).
    sd, se = _mc(estimand, reps=300, n=2000, seed=11)
    assert np.all(np.abs(se / sd - 1.0) < 0.15), (sd, se)


def test_firpo_analytic_se_is_below_the_known_score_se():
    # Firpo (2007): with an estimated score the reweighting estimator is
    # more precise than with the true one, so the corrected SE lies below
    # the known-score SE that the influence function without the logit
    # term gives (same data, same quantiles, same densities).
    from statspai.qte._firpo import firpo_influence_se, firpo_quantiles, logit_pscore

    df = _qte_frame(3000, np.random.default_rng(3))
    taus = np.array([0.25, 0.5, 0.75])
    r = sp.qte(df, "y", "d", quantiles=list(taus), controls=["x1", "x2"], se="analytic")
    X = df[["x1", "x2"]].to_numpy(float)
    D = df["d"].to_numpy(int)
    Y = df["y"].to_numpy(float)
    p = np.clip(logit_pscore(X, D, trim=None), 0.001, 0.999)
    q1, q0 = firpo_quantiles(Y, D, p, taus)
    known = firpo_influence_se(Y, D, p, taus, q1, q0)
    np.testing.assert_allclose(r.effects, q1 - q0, rtol=0, atol=1e-12)
    assert np.all(r.se < known)


@pytest.mark.parametrize(
    ("estimand", "trim_method"), [("qte", "clip"), ("qtt", "drop")]
)
def test_firpo_analytic_se_with_trimming_tracks_the_sampling_sd(estimand, trim_method):
    # A steep score (slope 1.8) puts ~10% of the fitted scores outside
    # [0.05, 0.95]; clipped scores no longer move with the logit
    # coefficients and dropped rows enter through the logit score only.
    # 200 replications: the Monte Carlo SD has a relative error of about
    # 1 / sqrt(400) = 5%, so 15% is three of those.
    sd, se = _mc(
        estimand,
        reps=200,
        n=2000,
        seed=5,
        slope=1.8,
        trim=0.05,
        trim_method=trim_method,
    )
    assert np.all(np.abs(se / sd - 1.0) < 0.15), (sd, se)


def test_firpo_no_controls_se_unchanged():
    # Without controls the score is the constant treated share; with
    # self-normalised weights it cancels, and the SE is the plain
    # known-score influence-function SE.
    from statspai.qte._firpo import firpo_influence_se, firpo_quantiles

    df = _qte_frame(1500, np.random.default_rng(9))
    taus = np.array([0.25, 0.5, 0.75])
    r = sp.qte(df, "y", "d", quantiles=list(taus), se="analytic")
    D = df["d"].to_numpy(int)
    Y = df["y"].to_numpy(float)
    p = np.full(len(D), D.mean())
    q1, q0 = firpo_quantiles(Y, D, p, taus)
    np.testing.assert_allclose(
        r.se, firpo_influence_se(Y, D, p, taus, q1, q0), rtol=1e-12
    )


def test_firpo_uniform_band_uses_the_corrected_influence():
    df = _qte_frame(2000, np.random.default_rng(4))
    r = sp.qte(
        df,
        "y",
        "d",
        quantiles=[0.25, 0.5, 0.75],
        controls=["x1", "x2"],
        se="analytic",
    )
    psi = r.model_info["influence"]
    assert psi.shape == (2000, 3)
    np.testing.assert_allclose(
        psi.std(axis=0, ddof=1) / np.sqrt(psi.shape[0]), r.se, rtol=1e-12
    )


# --------------------------------------------------------------------------
# H11: sp.aipw(ps_covariates=) against Stata teffects aipw
# --------------------------------------------------------------------------


def _aipw_frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261209)
    n = 800
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.4, n).astype(float)
    z1 = 0.5 * x1 + rng.normal(size=n)
    z2 = rng.binomial(1, 0.5, n).astype(float)
    cl = rng.integers(0, 120, n).astype(float)
    p = 1 / (1 + np.exp(-(-0.3 + 0.7 * z1 + 0.6 * z2 - 0.4 * x2)))
    d = (rng.uniform(size=n) < p).astype(float)
    y = 1 + 0.8 * x1 - 0.5 * x2 + 0.3 * z1 + 1.2 * d + 0.4 * d * x1 + rng.normal(size=n)
    yb = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-0.2 + 0.6 * x1 + 0.5 * d)))).astype(
        float
    )
    df = pd.DataFrame(dict(y=y, yb=yb, d=d, x1=x1, x2=x2, z1=z1, z2=z2, cl=cl))
    # the bytes Stata read: every value written with %.6f
    return df.round(6)


_STATA = dict(cross_fit=False, trim=0, se_method="sandwich")


def test_aipw_ps_covariates_matches_teffects_aipw():
    # teffects aipw (y x1 x2) (d z1 z2 x2), pomeans
    #   POmean0 .773324229486691 (.0650078116939413)
    #   POmean1 2.14330932793619 (.0719409727256523)
    # teffects aipw (y x1 x2) (d z1 z2 x2)
    #   ATE 1.3699850984495 (.0773665250036641)
    r = sp.aipw(
        _aipw_frame(),
        "y",
        "d",
        ["x1", "x2"],
        ps_covariates=["z1", "z2", "x2"],
        **_STATA,
    )
    po = r.model_info["potential_outcome_means"]
    po_se = r.model_info["potential_outcome_means_se"]
    np.testing.assert_allclose(r.estimate, 1.3699850984495, rtol=1e-9)
    np.testing.assert_allclose(r.se, 0.0773665250036641, rtol=1e-7)
    np.testing.assert_allclose(po[0], 0.773324229486691, rtol=1e-9)
    np.testing.assert_allclose(po[1], 2.14330932793619, rtol=1e-9)
    np.testing.assert_allclose(po_se[0], 0.0650078116939413, rtol=1e-7)
    np.testing.assert_allclose(po_se[1], 0.0719409727256523, rtol=1e-7)
    assert r.model_info["ps_covariates"] == ["z1", "z2", "x2"]


def test_aipw_ps_covariates_cluster_matches_teffects():
    # teffects aipw (y x1 x2) (d z1 z2 x2), vce(cluster cl)
    #   ATE 1.3699850984495 (.075966642232146)
    r = sp.aipw(
        _aipw_frame(),
        "y",
        "d",
        ["x1", "x2"],
        ps_covariates=["z1", "z2", "x2"],
        cluster="cl",
        **_STATA,
    )
    np.testing.assert_allclose(r.estimate, 1.3699850984495, rtol=1e-9)
    np.testing.assert_allclose(r.se, 0.075966642232146, rtol=1e-7)


def test_aipw_ps_covariates_logit_outcome_matches_teffects():
    # teffects aipw (yb x1, logit) (d z1 z2)
    #   ATE .104747570484125 (.0418060083575954)
    r = sp.aipw(
        _aipw_frame(),
        "yb",
        "d",
        ["x1"],
        ps_covariates=["z1", "z2"],
        outcome_model="logit",
        **_STATA,
    )
    np.testing.assert_allclose(r.estimate, 0.104747570484125, rtol=1e-8)
    np.testing.assert_allclose(r.se, 0.0418060083575954, rtol=1e-6)


def test_aipw_ps_covariates_default_is_covariates():
    df = _aipw_frame()
    a = sp.aipw(df, "y", "d", ["x1", "x2", "z1"], **_STATA)
    b = sp.aipw(
        df,
        "y",
        "d",
        ["x1", "x2", "z1"],
        ps_covariates=["x1", "x2", "z1"],
        **_STATA,
    )
    assert a.estimate == b.estimate
    assert a.se == b.se


def test_aipw_ps_covariates_with_known_propensity_refused():
    df = _aipw_frame()
    with pytest.raises(MethodIncompatibility, match="ps_covariates"):
        sp.aipw(df, "y", "d", ["x1"], ps_covariates=["z1"], propensity=0.5)
