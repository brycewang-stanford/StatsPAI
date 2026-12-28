"""Bootstrap and grid options of the quantile treatment effects against R.

``_fixtures/_generate_opt27_qte.R`` re-estimates every bootstrap replication
in R on the rows that the Python generator draws
(``_generate_opt27_qte_rows.py`` writes them out): the order statistics of the
reweighted samples (checked against ``qte::unc_qte``, which reads them off a
table), ``quantreg::rq`` for the conditional ones,
``fixest::feols`` with ``quantreg::rq`` for the panel, and the published
formulas with ``stats::glm`` for the rest. The standard error of a bootstrap is
then no longer random, so it is compared like an estimate.

The analytic standard error of ``sp.dist_iv`` has a known truth instead: the
large-sample variance of a design whose distributions are all normal.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_qte_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "dq_iv.csv")
PANEL = pd.read_csv(FIX / "qte_panel_hd.csv")
TAUS = R["taus"]
SEED, B = 5, 8


def quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


# quantiles are data points or interpolations between them: rounding only,
# except where the weights come from a logit (converged to 1e-10)
@pytest.mark.parametrize(
    "method", ["firpo_qte", "firpo_qtt", "conditional_qr", "distribution"]
)
def test_bootstrap_of_the_quantile_effects(method):
    res = quiet(
        sp.qte,
        DATA,
        y="y",
        treatment="d",
        controls=["x1", "x2"],
        quantiles=R["taus_qr"] if method == "conditional_qr" else TAUS,
        method=method,
        se="bootstrap",
        n_boot=B,
        seed=SEED,
    )
    want = R[method]
    np.testing.assert_allclose(res.se, want["se"], rtol=1e-8)
    np.testing.assert_allclose(res.ci_lower, want["lower"], rtol=1e-8)
    np.testing.assert_allclose(res.ci_upper, want["upper"], rtol=1e-8)


def test_the_units_of_a_control_do_not_matter():
    """The score of ``method='distribution'`` is the maximum-likelihood logit."""

    def fit(scale):
        return quiet(
            sp.qte,
            DATA.assign(x1=DATA.x1 * scale),
            y="y",
            treatment="d",
            controls=["x1", "x2"],
            method="distribution",
            n_boot=2,
        ).effects

    np.testing.assert_allclose(fit(2.0**10), fit(1.0), rtol=1e-9)
    np.testing.assert_allclose(fit(2.0**-10), fit(1.0), rtol=1e-9)


@pytest.mark.parametrize("name", ["iv", "iv_nocov"])
def test_bootstrap_of_the_complier_effects(name):
    res = quiet(
        sp.dist_iv,
        DATA,
        y="y",
        treat="d",
        instrument="z",
        covariates=["x1", "x2"] if name == "iv" else None,
        quantiles=TAUS,
        se="bootstrap",
        n_boot=B,
        seed=SEED,
    )
    np.testing.assert_allclose(res.se_q, R[name]["se"], rtol=1e-9)


@pytest.mark.parametrize("method", ["canay", "pooled"])
def test_bootstrap_of_the_panel_effects(method):
    res = quiet(
        sp.qte_hd_panel,
        PANEL,
        y="y",
        treat="d",
        unit="unit",
        time="time",
        covariates=[f"x{k}" for k in range(1, 9)],
        quantiles=TAUS,
        method=method,
        lasso_alpha=1e-10,
        n_boot=B,
        seed=SEED,
    )
    assert len(res.selected_controls) == 8
    np.testing.assert_allclose(res.se, R[f"panel_{method}"]["se"], rtol=1e-8)


@pytest.mark.parametrize("name,size", [("coarse", 7), ("fine", 400)])
def test_grid_of_the_distribution_functions(name, size):
    res = quiet(
        sp.distributional_te,
        DATA,
        y="y",
        treatment="d",
        x=["x1", "x2"],
        method="ipw",
        n_grid=size,
        n_boot=2,
    )
    want = R["grid"][name]
    np.testing.assert_allclose(res.grid, want["grid"], rtol=1e-12)
    np.testing.assert_allclose(res.dte, want["dte"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(res.ks_stat, want["ks"], rtol=1e-9)
    np.testing.assert_allclose(res.cvm_stat, want["cvm"], rtol=1e-9)


def complier_design(seed, n, always, complier, p_z):
    """Always-takers N(3, 1); never-takers N(0, 1); compliers N(0, 1) + D."""
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    a, c = u < always, (u >= always) & (u < always + complier)
    z = (rng.random(n) < p_z).astype(int)
    d = np.where(a, 1, np.where(c, z, 0))
    return pd.DataFrame({"y": rng.normal(size=n) + d + 2.0 * a, "d": d, "z": z})


def asymptotic_se(n, always, complier, p_z, taus):
    """Delta method for the difference of the two complier quantiles.

    The influence function is minus the difference between the instrument arms
    of ``W = D g1 + (1 - D) g0``, ``g = (1{Y <= q} - tau) / (share f(q))``.
    """
    q0 = norm.ppf(taus)
    q1, never = q0 + 1.0, 1.0 - always - complier
    f = complier * norm.pdf(q0)
    out = np.zeros(len(taus))
    for arm, p in ((1, p_z), (0, 1.0 - p_z)):
        # (weight, P(1{Y <= q} = 1)) of each type; the complier's own is tau
        parts = [(always, norm.cdf(q1 - 3.0)), (never, norm.cdf(q0)), (complier, taus)]
        mean = sum(w * (prob - taus) / f for w, prob in parts)
        square = sum(
            w * (prob * (1 - taus) ** 2 + (1 - prob) * taus**2) / f**2
            for w, prob in parts
        )
        out += (square - mean**2) / p
    return np.sqrt(out / n)


@pytest.mark.parametrize(
    "always,complier,p_z", [(0.5, 0.3, 0.5), (0.5, 0.3, 0.25), (0.0, 0.6, 0.5)]
)
def test_analytic_se_of_the_complier_effects(always, complier, p_z):
    """Two errors made it up to twice too large with always-takers: the share
    of ``Z = 1`` counted as known, and the density took the always-takers in.

    Tolerance: the kernel density of 200,000 rows is within 4 percent."""
    n, taus = 200_000, np.array([0.25, 0.5, 0.75])
    res = sp.dist_iv(
        complier_design(3, n, always, complier, p_z),
        y="y",
        treat="d",
        instrument="z",
        quantiles=taus,
        se="analytic",
    )
    truth = asymptotic_se(n, always, complier, p_z, taus)
    np.testing.assert_allclose(res.se_q, truth, rtol=0.05)


def test_analytic_se_with_a_covariate():
    """With covariates the logit of the instrument is part of it."""
    data = complier_design(4, 40_000, 0.4, 0.4, 0.5)
    data["x"] = np.random.default_rng(1).normal(size=len(data))
    data["y"] += 2.0 * data["x"]
    kw = dict(y="y", treat="d", instrument="z", quantiles=[0.25, 0.5, 0.75])
    plain = sp.dist_iv(data, se="analytic", **kw)
    adjusted = sp.dist_iv(data, se="analytic", covariates=["x"], **kw)
    boot = sp.dist_iv(data, se="bootstrap", n_boot=60, covariates=["x"], **kw)
    # adjusting for a strong predictor of the outcome is more precise, and a
    # bootstrap of 60 draws has a standard error of 9 percent
    assert np.all(adjusted.se_q < plain.se_q)
    np.testing.assert_allclose(adjusted.se_q, boot.se_q, rtol=0.35)


def test_analytic_se_where_the_complier_density_is_not_positive():
    """The signed kernel estimate can be negative in a small sample. It was
    raised to 1e-12, which gave a standard error of 1e10; now NaN and a warning."""
    from statspai.exceptions import AssumptionWarning
    from statspai.qte.dist_iv import _analytic_se

    rng = np.random.default_rng(0)
    d, z = np.tile([1.0, 0.0, 0.0, 0.0], 50), np.tile([1.0, 0.0, 1.0, 0.0], 50)
    y = rng.normal(size=200)
    # always-takers only at one place: kappa_1 is negative around y = 6
    y, d, z = np.r_[y, np.full(20, 6.0)], np.r_[d, np.ones(20)], np.r_[z, np.zeros(20)]
    at = (y, d, z, None, np.array([0.5, 0.9]), np.array([0.0, 6.0]), np.zeros(2), 0.4)
    with pytest.warns(AssumptionWarning, match="not positive at quantile.s. 0.9"):
        se = _analytic_se(*at)
    assert 0 < se[0] < 1 and np.isnan(se[1])
