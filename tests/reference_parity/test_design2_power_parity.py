"""``sp.power`` and its design functions against Stata 18 ``power``, SSC
``pcpanel``, R ``WebPower`` and R ``ivmodel``.

Frozen references:

* ``_fixtures/design2_Stata.csv`` from ``_generate_design2_Stata.do``:
  ``power onecorrelation``, ``power twomeans`` (``knownsds``: the z test of
  ``sp.power('rct')``; ``cluster``: ``sp.power('cluster_rct')``; the t
  tests), ``power onemean``, ``power pairedmeans`` and ``power rsquared``
  (``sp.power_ols``), each stored result written with 17 digits.
* ``_fixtures/design2_pcpanel_Stata.txt``: the ``outfile()`` of
  ``pc_dd_analytic`` (pcpanel 3.2, Burlig, Preonas and Woerman), which
  prints four decimals, for ``sp.power_did``.
* ``_fixtures/design2_rdpower_Stata.txt``: the table ``rdpower`` 3.0
  prints when it is given the variance and the sample sizes instead of
  data (three decimals; it stores nothing in that mode).
* ``_fixtures/design2_R.json`` from ``_generate_design2_R.R``:
  ``WebPower::wp.regression`` and ``ivmodel::TSLS.power``.

Conventions the numbers depend on are stated at each test.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "design2_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(_FIX / "design2_Stata.csv", float_precision="round_trip").set_index(
    "key"
)["value"]

#: Closed-form normal / noncentral t / noncentral F probabilities computed
#: by two libraries: 1e-10 relative (observed below 1e-12).
RTOL = 1e-10


# --------------------------------------------------------------------------
# power onecorrelation
# --------------------------------------------------------------------------


def test_power_onecorrelation_power():
    f = sp.power_onecorrelation
    assert f(n=50, effect_size=0.3).power == pytest.approx(S["cor_power_two"], rel=RTOL)
    one = f(n=40, effect_size=0.5, r0=0.2, alternative="greater")
    assert one.power == pytest.approx(S["cor_power_one"], rel=RTOL)
    neg = f(n=120, effect_size=-0.25, alpha=0.01)
    assert neg.power == pytest.approx(S["cor_power_neg"], rel=RTOL)
    # the dispatcher reaches the same function
    via = sp.power("onecorrelation", n=50, effect_size=0.3)
    assert via.power == pytest.approx(S["cor_power_two"], rel=RTOL)


def test_power_onecorrelation_sample_size_and_detectable_correlation():
    f = sp.power_onecorrelation
    solved = f(effect_size=0.3, power=0.8)
    assert solved.n == S["cor_n"]
    # power onecorrelation ..., nfractional
    assert solved.params["n_exact"] == pytest.approx(S["cor_n_exact"], rel=1e-9)
    # r(ra): closed form on Fisher's z scale
    upper = f(n=100, power=0.8)
    assert upper.effect_size == pytest.approx(S["cor_mde_upper"], rel=1e-9)
    lower = f(n=100, power=0.8, r0=0.1, direction="lower")
    assert lower.effect_size == pytest.approx(S["cor_mde_lower"], rel=1e-9)


# --------------------------------------------------------------------------
# sp.power('rct') / ('cluster_rct') / t tests: Stata power twomeans & co.
# --------------------------------------------------------------------------


def test_power_rct_is_twomeans_knownsds():
    p = sp.power("rct", n=500, effect_size=0.3)
    assert p.power == pytest.approx(S["rct_power"], rel=RTOL)
    # sd(4), nratio(2): n is the total, ratio = treated / control
    p = sp.power("rct", n=300, effect_size=1.5, sigma=4, ratio=2)
    assert p.power == pytest.approx(S["rct_power_ratio"], rel=RTOL)


def test_power_rct_sample_size_is_twomeans():
    solved = sp.power("rct", effect_size=0.3, power=0.8)
    # Stata rounds each arm up: N1 = 175, N = 350. The smallest total that
    # reaches the target is 349; both are reported.
    assert solved.params["n_per_arm"] == S["rct_n1"]
    assert solved.params["n_total_per_arm_rounded"] == S["rct_n"]
    assert solved.params["n_exact"] == pytest.approx(S["rct_n_exact"], rel=1e-9)
    assert solved.n == int(np.ceil(S["rct_n_exact"]))


def test_power_rct_detectable_effect_is_twomeans():
    # r(delta) of power twomeans ..., n() power(): a root found numerically
    # on both sides, to full precision since the six-decimal rounding of
    # sp.power(effect_size=None) / sp.mde was removed (observed 2e-16).
    got = sp.power("rct", n=400, power=0.8).effect_size
    assert got == pytest.approx(S["rct_mde"], rel=1e-9)
    got = sp.mde("rct", n=250, power_target=0.9, alpha=0.01, sigma=2.5).effect_size
    assert got == pytest.approx(S["rct_mde_sd"], rel=1e-9)


def test_power_cluster_rct_is_twomeans_cluster():
    # power twomeans, cluster k1() k2() m1() m2() rho(): n is k1 + k2
    p = sp.power("cluster_rct", n=40, cluster_size=30, effect_size=0.3, icc=0.05)
    assert p.power == pytest.approx(S["crt_power"], rel=RTOL)
    p = sp.power("cluster_rct", n=60, cluster_size=15, effect_size=0.25, icc=0.02)
    assert p.power == pytest.approx(S["crt_power2"], rel=RTOL)
    solved = sp.power(
        "cluster_rct", effect_size=0.3, power=0.8, cluster_size=20, icc=0.05
    )
    assert solved.params["n_clusters_per_arm"] == S["crt_k1"]
    assert solved.params["n_exact"] == pytest.approx(2 * S["crt_k1_exact"], rel=1e-9)
    size = sp.power(
        "cluster_rct", n=24, effect_size=0.4, power=0.8, cluster_size=None, icc=0.05
    )
    # the cluster size solves a closed form; both sides solve it numerically
    assert size.params["cluster_size_exact"] == pytest.approx(
        S["crt_m_exact"], rel=1e-8
    )


def test_power_t_tests_are_stata_power():
    # n is the total sample size, as in Stata's n()
    two = sp.power("twomeans", n=200, effect_size=0.5)
    assert two.power == pytest.approx(S["tt_two_power"], rel=RTOL)
    one = sp.power("onemean", n=60, effect_size=0.4, sigma=1.5)
    assert one.power == pytest.approx(S["tt_one_power"], rel=RTOL)
    paired = sp.power("pairedmeans", n=80, effect_size=0.3, sigma=1.2)
    assert paired.power == pytest.approx(S["tt_paired_power"], rel=RTOL)
    solved = sp.power("twomeans", effect_size=0.5, power=0.9)
    # power twomeans ..., nfractional reports N1; the root is found
    # numerically on both sides
    assert solved.params["n_exact"] == pytest.approx(2 * S["tt_two_n1_exact"], rel=1e-7)
    assert solved.params["n1"] == np.ceil(S["tt_two_n1_exact"])


# --------------------------------------------------------------------------
# power_ols: Stata power rsquared, R WebPower::wp.regression
# --------------------------------------------------------------------------

OLS_STATA = {
    "a": dict(n=500, effect_size=0.2),
    "b": dict(n=100, effect_size=0.3, n_covariates=3, r2_other=0.1),
    "c": dict(
        n=80, effect_size=1.2, sigma=4.0, r2_other=0.35, n_covariates=6, alpha=0.01
    ),
}


@pytest.mark.parametrize("tag", sorted(OLS_STATA))
def test_power_ols_is_power_rsquared(tag):
    """``power rsquared R2_R R2_F, ntested(1) ncontrol(k)`` with the two
    R-squared of the docstring's Notes (the do-file computes them)."""
    kw = OLS_STATA[tag]
    assert sp.power_ols(**kw).power == pytest.approx(S[f"ols_power_{tag}"], rel=RTOL)
    assert sp.power("ols", **kw).power == pytest.approx(S[f"ols_power_{tag}"], rel=RTOL)


def test_power_ols_sample_size_is_power_rsquared():
    kw = {k: v for k, v in OLS_STATA["c"].items() if k != "n"}
    assert sp.power("ols", power=0.8, **kw).n == S["ols_n_c"]
    assert sp.power("ols", effect_size=0.2, power=0.9).n == S["ols_n_a"]


@pytest.mark.parametrize("case", R["power_ols"], ids=lambda c: f"n{c['n']}")
def test_power_ols_is_wp_regression(case):
    """``wp.regression(n, p1 = k + 1, p2 = k, f2)``. WebPower's noncentral
    F probabilities agree with Stata's and scipy's to 6e-10 (Stata and
    scipy agree to 5e-13 above), hence 1e-8 here."""
    got = sp.power_ols(
        n=case["n"],
        effect_size=case["effect_size"],
        sigma=case["sigma"],
        r2_other=case["r2_other"],
        n_covariates=case["n_covariates"],
        alpha=case["alpha"],
    )
    assert got.power == pytest.approx(case["power"], rel=1e-8)


# --------------------------------------------------------------------------
# power_iv: R ivmodel::TSLS.power
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", R["power_iv"], ids=lambda c: f"n{c['n']}")
def test_power_iv_is_tsls_power(case):
    """``TSLS.power(n, beta, rho_ZD, sigmau, sigmaDsq = 1)``: the endogenous
    regressor has unit variance and the instrument explains ``rho_ZD^2`` of
    it. The first_stage_f= spelling is the same formula at
    ``r2_z = F / (F + n)``, checked as an identity."""
    kw = dict(
        n=case["n"],
        effect_size=case["effect_size"],
        sigma=case["sigma"],
        alpha=case["alpha"],
    )
    assert sp.power_iv(r2_z=case["r2_z"], **kw).power == pytest.approx(
        case["power"], rel=RTOL
    )
    assert sp.power("iv", r2_z=case["r2_z"], **kw).power == pytest.approx(
        case["power"], rel=RTOL
    )
    f_stat = case["n"] * case["r2_z"] / (1 - case["r2_z"])
    assert sp.power_iv(first_stage_f=f_stat, **kw).power == pytest.approx(
        case["power"], rel=RTOL
    )


# --------------------------------------------------------------------------
# power_did: pc_dd_analytic
# --------------------------------------------------------------------------


def _pcpanel_rows():
    """(solved quantity, n, mde, power, p, pre, post, variance, ar1) of every
    call in the outfile."""
    lines = (_FIX / "design2_pcpanel_Stata.txt").read_text(encoding="utf-8").split("\n")
    solved = [
        ln.split("solved for ")[1].split(",")[0] for ln in lines if "solved for" in ln
    ]
    rows = [
        [float(v) for v in lines[i + 2].split()]
        for i, ln in enumerate(lines)
        if re.match(r"\s+n\s+mde\s+power", ln)
    ]
    assert len(solved) == len(rows) == 27
    key = {"power": "power", "minimum detectable effect": "mde", "sample size": "n"}
    return [(key[s], *r) for s, r in zip(solved, rows)]


PCPANEL = _pcpanel_rows()


def _did_kwargs(p, pre, post, variance, ar1):
    return dict(
        n_periods=int(pre + post),
        n_treated_periods=int(post),
        rho=ar1,
        sigma=float(np.sqrt(variance)),
        prop_treat=p,
    )


def _id(row):
    return f"{row[0]}-n{row[1]:g}-d{row[2]:g}-T{row[5]:g}+{row[6]:g}-ar{row[8]:g}"


@pytest.mark.parametrize(
    "row", [r for r in PCPANEL if r[0] == "power" and r[8] > 0], ids=_id
)
def test_power_did_t_is_pc_dd_analytic_power(row):
    """``pc_dd_analytic, n() mde() pre() post() p() sd() ar1()``. pcpanel
    prints four decimals, so the comparison is absolute at half a unit of
    the last one. It uses Student-t quantiles with n degrees of freedom and
    one rejection region: ``test='t'``. The default ``test='z'`` has the
    same standard error and is larger by the normal-for-t difference."""
    _, n, mde, power, *design = row
    kw = _did_kwargs(*design)
    got = sp.power_did(n, mde, test="t", **kw).power
    assert got == pytest.approx(power, abs=5.1e-5)
    assert sp.power("did", n=n, effect_size=mde, test="t", **kw).power == got
    # the default: same standard error, normal quantiles, both tails
    z = float(sp.power_did(n, mde, **kw).power)
    t_crit = stats.t.ppf(0.975, n)
    shift = stats.t.ppf(got, n) + t_crit  # |effect| / se, from the t form
    z_crit = stats.norm.ppf(0.975)
    assert z == pytest.approx(
        stats.norm.cdf(shift - z_crit) + stats.norm.cdf(-shift - z_crit), rel=1e-9
    )


@pytest.mark.parametrize("row", [r for r in PCPANEL if r[0] == "mde"], ids=_id)
def test_power_did_t_is_pc_dd_analytic_mde(row):
    _, n, mde, power, *design = row
    got = sp.power("did", n=n, power=power, test="t", **_did_kwargs(*design))
    assert got.effect_size == pytest.approx(mde, abs=5.1e-5)


@pytest.mark.parametrize("row", [r for r in PCPANEL if r[0] == "n"], ids=_id)
def test_power_did_t_sample_size_against_pc_dd_analytic(row):
    """pcpanel reports the root of ``(t_a + t_power) se(n) = mde`` rounded
    to the nearest integer, so its n can fall short of the target (592 for
    a root of 592.09); ``sp.power`` returns the smallest n that reaches it.
    The two therefore differ by at most one, in one direction."""
    _, n, mde, power, *design = row
    kw = _did_kwargs(*design)
    got = sp.power("did", effect_size=mde, power=power, test="t", **kw).n
    assert got in (n, n + 1)
    assert sp.power_did(got, mde, test="t", **kw).power >= power
    assert sp.power_did(got - 1, mde, test="t", **kw).power < power
    if got == n + 1:  # pcpanel's n is just below the target
        short = sp.power_did(n, mde, test="t", **kw).power
        assert power - 1e-3 < short < power


def test_pc_dd_analytic_without_serial_correlation_changes_degrees_of_freedom():
    """With ``ar1(0)`` pc_dd_analytic leaves its serial-correlation formula
    for one with n T - n - T degrees of freedom (its output says "assume zero
    serial correlation"), which is discontinuous in ar1: ``ar1(0.0001)``
    gives the n-degrees-of-freedom number. The standard error is ours in
    both; the rows are reproduced with the other degrees of freedom."""
    rows = [r for r in PCPANEL if r[0] == "power" and r[8] == 0]
    assert len(rows) == 4
    for _, n, mde, power, p, pre, post, variance, ar1 in rows:
        periods = pre + post
        se = np.sqrt(variance * (1 / pre + 1 / post) / (p * (1 - p) * n))
        df = n * periods - n - periods
        want = stats.t.cdf(mde / se - stats.t.ppf(0.975, df), df)
        assert want == pytest.approx(power, abs=5.1e-5)
        # ours at rho = 0 has that standard error: recover it from the power
        kw = _did_kwargs(p, pre, post, variance, 0.0)
        got = float(sp.power_did(n, mde, test="t", **kw).power)
        shift = stats.t.ppf(got, n) + stats.t.ppf(0.975, n)
        assert mde / shift == pytest.approx(se, rel=1e-9)


def test_pc_dd_analytic_negative_ar1_is_not_an_ar1_process():
    """For a negative ``ar1()`` pc_dd_analytic's numbers are reproduced by a
    lag-k autocorrelation of ``-|rho|^k``. An AR(1) process has ``rho^k``,
    positive at even lags, which is what ``sp.power_did`` uses. With one
    period on each side only lag 1 enters and the two agree."""
    rows = [r for r in PCPANEL if r[0] == "power" and r[8] < 0]
    assert len(rows) == 4
    for _, n, mde, power, p, pre, post, variance, ar1 in rows:
        pre, post = int(pre), int(post)
        c = np.r_[np.full(pre, -1 / pre), np.full(post, 1 / post)]
        lag = np.abs(np.subtract.outer(np.arange(pre + post), np.arange(pre + post)))
        signed = np.where(lag == 0, 1.0, -np.abs(ar1) ** lag)
        se = np.sqrt(variance * (c @ signed @ c) / (p * (1 - p) * n))
        want = stats.t.cdf(mde / se - stats.t.ppf(0.975, n), n)
        assert want == pytest.approx(power, abs=5.1e-5)
        ours = sp.power_did(
            n, mde, test="t", **_did_kwargs(p, pre, post, variance, ar1)
        ).power
        if pre == post == 1:
            assert ours == pytest.approx(power, abs=5.1e-5)
        else:
            # the true AR(1) variance; the two differ in the second decimal
            true_se = np.sqrt(variance * (c @ (ar1**lag) @ c) / (p * (1 - p) * n))
            assert ours == pytest.approx(
                stats.t.cdf(mde / true_se - stats.t.ppf(0.975, n), n), rel=1e-12
            )
            assert abs(ours - power) > 0.01


def test_power_did_variance_is_the_simulated_variance_for_negative_rho():
    """Independent evidence for ``rho^k``: the variance of the difference in
    post-minus-pre means of simulated AR(1) series with rho = -0.4."""
    rng = np.random.default_rng(20261220)
    rho, pre, post, reps = -0.4, 2, 2, 400_000
    e = np.empty((reps, pre + post))
    e[:, 0] = rng.normal(size=reps)
    for t in range(1, pre + post):
        e[:, t] = rho * e[:, t - 1] + np.sqrt(1 - rho**2) * rng.normal(size=reps)
    change = e[:, pre:].mean(axis=1) - e[:, :pre].mean(axis=1)
    # c'Rc = 0.672 with rho^k and 0.992 with -|rho|^k; the Monte Carlo
    # standard error of the simulated variance is about 0.0015.
    assert change.var() == pytest.approx(0.672, abs=0.008)
    n, effect = 200, 0.2
    got = float(sp.power_did(n, effect, 4, 2, rho=rho).power)
    shift = effect / np.sqrt(0.672 / (0.25 * n))
    z = stats.norm.ppf(0.975)
    assert got == pytest.approx(
        stats.norm.cdf(shift - z) + stats.norm.cdf(-shift - z), rel=1e-12
    )


# --------------------------------------------------------------------------
# power_rd: the power map of rdpower, and the kernel constants
# --------------------------------------------------------------------------


def _rdpower_tables():
    text = (_FIX / "design2_rdpower_Stata.txt").read_text(encoding="utf-8")
    specs = [
        [float(v) for v in m.split()] for m in re.findall(r"^SPEC (.+)$", text, re.M)
    ]
    taus = [
        [float(v) for v in m.split()]
        for m in re.findall(r"^\s+\|((?:\s+-?\d+\.\d{3}){5})\s*$", text, re.M)
    ]
    power = [
        [float(v) for v in m.split()]
        for m in re.findall(r"^Robust bias-corrected \|(.+)$", text, re.M)
    ]
    assert len(specs) == len(taus) == len(power) == 5
    return list(zip(specs, taus, power))


#: (kernel, sigma) whose boundary constant sigma^2 C_K is the variance()
#: given to rdpower in each spec of the do-file.
RD_SPECS = [
    ("triangular", 1.0),
    ("uniform", 1.0),
    ("triangular", 1.0),
    ("epanechnikov", 1.0),
    ("triangular", 2.0),
]


@pytest.mark.parametrize("i", range(5))
def test_power_rd_power_map_is_rdpower_without_data(i):
    """``rdpower, tau() nsamples() bias(0 0) variance(V V) samph(h h)
    sampsi()`` evaluates the two-sided normal power at
    ``se^2 = 2 V / (n h)``, n the two sides together. ``sp.power_rd`` is
    that map at ``V = sigma^2 C_K / f`` (density 1 here). rdpower prints
    three decimals; what the reference does not check is C_K itself
    (next test)."""
    (tau, n_side, variance, h), taus, powers = _rdpower_tables()[i]
    kernel, sigma = RD_SPECS[i]
    assert taus[-1] == pytest.approx(tau, abs=5e-4)
    for mult, want in zip((0.0, 0.2, 0.5, 0.8, 1.0), powers):
        got = sp.power_rd(
            n=2 * n_side,
            effect_size=mult * tau,
            bandwidth=h,
            kernel=kernel,
            sigma=sigma,
        ).power
        assert got == pytest.approx(want, abs=5.1e-4), (mult, variance)


KERNELS = {
    "uniform": lambda u: 0.5 + 0.0 * u,
    "triangular": lambda u: 1.0 - u,
    "epanechnikov": lambda u: 0.75 * (1.0 - u**2),
}


@pytest.mark.parametrize("kernel", sorted(KERNELS))
def test_power_rd_kernel_constant_is_the_boundary_variance_integral(kernel):
    """C_K = (mu2^2 nu0 - 2 mu1 mu2 nu1 + mu1^2 nu2) / (mu0 mu2 - mu1^2)^2
    with the kernel moments on [0, 1], by quadrature; the constant is
    recovered from the power ``sp.power_rd`` returns."""
    k = KERNELS[kernel]
    mu = [integrate.quad(lambda u: u**j * k(u), 0, 1)[0] for j in range(3)]
    nu = [integrate.quad(lambda u: u**j * k(u) ** 2, 0, 1)[0] for j in range(3)]
    c_k = (mu[2] ** 2 * nu[0] - 2 * mu[1] * mu[2] * nu[1] + mu[1] ** 2 * nu[2]) / (
        mu[0] * mu[2] - mu[1] ** 2
    ) ** 2
    n, h, f, sigma, effect = 3000, 0.2, 1.5, 1.3, 0.3
    got = sp.power_rd(
        n, effect, bandwidth=h, kernel=kernel, density_at_cutoff=f, sigma=sigma
    ).power
    shift = effect / (sigma * np.sqrt(2 * c_k / (n * h * f)))
    z = stats.norm.ppf(0.975)
    assert got == pytest.approx(
        stats.norm.cdf(shift - z) + stats.norm.cdf(-shift - z), rel=1e-10
    )
