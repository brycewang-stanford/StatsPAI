"""Kernel tests of independence, symmetry, homoskedasticity and of a
parametric density against R.

``_fixtures/_generate_np_density_tests_R.R`` runs np 0.70 and GoFKernel on
``np_semi_data.csv`` (80 rows) and freezes the numbers in
``np_density_tests_R.json``. Nothing here calls R.

Conventions the numbers depend on (each is pinned below):

* ``np::npdeptest`` chooses the bandwidths of the joint density separately
  from those of the marginal densities; ``joint_bandwidth=`` passes them.
* ``np::npsymtest`` standardises the data and reflects them about the mean, so
  its ``bw`` is in standard deviations.
* ``np::npcmstest`` divides the moment by ``n^2`` where StatsPAI's U-statistic
  has ``n (n - 1)``: ``In`` differs by ``(n - 1) / n`` and ``Jn`` by its square
  root. The homoskedasticity test is that moment test applied to
  ``u^2 - mean(u^2)``.
* np integrates the entropy numerically to its own tolerance; StatsPAI's
  quadrature agrees with ``stats::integrate`` at ``rel.tol = 1e-12`` to 1e-13
  in one dimension.
* ``GoFKernel::fan.test`` is not centred under the null (recorded in the
  fixture), so it is not a reference for ``sp.npdens_test``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "np_density_tests_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "np_semi_data.csv")  # 3 decimals
N = len(D)

# -- sp.npindep_test ----------------------------------------------------------

# The grid sum of the statistic against np's adaptive integration: observed
# at most 2.5e-7. The grid is at least twice as fine as the bandwidth; with a
# fixed 100 x 100 grid the third pair (bandwidth 0.031 for ``inst``) was
# 1.6e-5 away.
PAIRS = {
    "a_w": ("a", "w", 1e-6),
    "z_y": ("z", "y", 1e-6),
    "a_inst": ("a", "inst", 1e-6),
}


@pytest.mark.parametrize("name", list(PAIRS))
def test_entropy_dependence_matches_npdeptest(name):
    x, y, rtol = PAIRS[name]
    ref = R["dep"][name]
    res = sp.npindep_test(
        D[x],
        D[y],
        statistic="entropy",
        bandwidth=[ref["bw_x"], ref["bw_y"]],
        joint_bandwidth=ref["bw_joint"],
        n_boot=0,
    )
    np.testing.assert_allclose(res.statistic, ref["Srho"], rtol=rtol)
    assert res.details["joint_bandwidth"] == pytest.approx(ref["bw_joint"])


def test_joint_bandwidth_equal_to_the_marginal_ones_changes_nothing():
    kw = dict(statistic="entropy", bandwidth=[0.4, 0.5], n_boot=19, seed=3)
    a = sp.npindep_test(D["a"], D["w"], **kw)
    b = sp.npindep_test(D["a"], D["w"], joint_bandwidth=[0.4, 0.5], **kw)
    assert a.statistic == b.statistic
    assert a.pvalue == b.pvalue


def test_isd_dependence_statistic_is_its_definition():
    # Ahmad and Li's statistic has no R implementation; this is the formula
    # of the docstring as explicit double loops over leave-one-out terms
    x, y = D["a"].to_numpy(), D["w"].to_numpy()
    hx, hy = 0.4, 0.5
    kx = stats.norm.pdf((x[:, None] - x[None, :]) / hx) / hx
    ky = stats.norm.pdf((y[:, None] - y[None, :]) / hy) / hy
    off = ~np.eye(N, dtype=bool)
    pairs = N * (N - 1.0)
    fx = np.array([kx[i, off[i]].mean() for i in range(N)])
    fy = np.array([ky[i, off[i]].mean() for i in range(N)])
    raw = (
        (kx * ky)[off].sum() / pairs
        + kx[off].sum() / pairs * ky[off].sum() / pairs
        - 2.0 * np.mean(fx * fy)
    )
    s = np.sqrt(2.0 * ((kx * ky)[off] ** 2).sum() * hx * hy / pairs)
    res = sp.npindep_test(x, y, bandwidth=[hx, hy], n_boot=0)
    np.testing.assert_allclose(res.raw, raw, rtol=1e-10)
    np.testing.assert_allclose(
        res.statistic, N * np.sqrt(hx * hy) * raw / s, rtol=1e-10
    )
    np.testing.assert_allclose(res.pvalue, stats.norm.sf(res.statistic), rtol=1e-12)


# -- sp.npsym_test ------------------------------------------------------------

SYM = {"w_half": "w", "m_03": "m", "w_default": "w", "a_default": "a"}


@pytest.mark.parametrize("name", list(SYM))
def test_entropy_symmetry_matches_npsymtest(name):
    ref = R["sym"][name]
    x = D[SYM[name]]
    assert ref["rotate_gap"] < 1e-12  # np reflects the standardised data
    np.testing.assert_allclose(ref["sd"], x.std(ddof=1), rtol=1e-13)
    h = ref["bw"] * ref["sd"]
    mean = sp.npsym_test(x, center="mean", statistic="entropy", bandwidth=h, n_boot=0)
    # np's own numerical integration: observed 6e-12 to 3.3e-7
    np.testing.assert_allclose(mean.statistic, ref["Srho"], rtol=1e-6)
    # the same integral by stats::integrate at rel.tol = 1e-12
    np.testing.assert_allclose(mean.statistic, ref["definition_mean"], rtol=1e-10)
    median = sp.npsym_test(x, statistic="entropy", bandwidth=h, n_boot=0)
    np.testing.assert_allclose(median.statistic, ref["definition_median"], rtol=1e-10)
    assert median.details["center"] == pytest.approx(float(np.median(x)))


def test_isd_symmetry_statistic_is_its_definition():
    # Ahmad and Li's statistic about a known centre, as explicit sums
    e = D["a"].to_numpy() - 0.1
    h = 0.4
    diff = stats.norm.pdf((e[:, None] - e[None, :]) / h)
    summ = stats.norm.pdf((e[:, None] + e[None, :]) / h)
    off = ~np.eye(N, dtype=bool)
    pairs = N * (N - 1.0) * h
    raw = (diff - summ)[off].sum() / pairs
    s = np.sqrt(2.0 * ((diff - summ)[off] ** 2).sum() / pairs)
    res = sp.npsym_test(D["a"], center=0.1, bandwidth=h, n_boot=0)
    np.testing.assert_allclose(res.raw, raw, rtol=1e-10)
    np.testing.assert_allclose(res.statistic, N * np.sqrt(h) * raw / s, rtol=1e-10)


# -- sp.nphet_test ------------------------------------------------------------

HET = {
    "y_on_a_w": ("y", ["a", "w"]),
    "s_on_a_b": ("s", ["a", "b"]),
    "p_on_z": ("p", ["z"]),
}


@pytest.mark.parametrize("name", list(HET))
def test_homoskedasticity_statistic_matches_npcmstest(name):
    y, xs = HET[name]
    ref = R["het"][name]
    res = sp.nphet_test(D, y, xs, mean=" + ".join(xs), bandwidth=ref["bw"], n_boot=0)
    # sums over 80 x 80 kernel weights of OLS residuals: rounding only
    # (observed 1e-14); In can be of order 1e-10, hence the absolute floor
    np.testing.assert_allclose(res.details["sigma2"], ref["sigma2"], rtol=1e-11)
    np.testing.assert_allclose(res.raw * (N - 1) / N, ref["In"], rtol=1e-8, atol=1e-18)
    np.testing.assert_allclose(
        res.statistic * np.sqrt((N - 1) / N), ref["Jn"], rtol=1e-8
    )
    np.testing.assert_allclose(res.pvalue, stats.norm.sf(res.statistic), rtol=1e-12)


# -- sp.npdens_test -----------------------------------------------------------


@pytest.mark.parametrize("name", ["a", "w"])
def test_fan_statistic_is_the_integrated_squared_difference(name):
    # stats::integrate of (fhat - K_h * f)^2 for the fitted normal; the
    # statistic leaves out the terms i = j of the double sum, which are
    # Kc(0) / (n h) with Kc the N(0, 2) density
    ref = R["fan"]["definition"][name]
    x, h = D[name].to_numpy(), ref["h"]
    res = sp.npdens_test(x, bandwidth=h, n_boot=0)
    m, s = x.mean(), x.std(ddof=1)
    square = 1.0 / (2.0 * np.sqrt(np.pi * (s * s + h * h)))
    cross = stats.norm.pdf(x, m, np.sqrt(s * s + 2.0 * h * h)).mean()
    double_sum = res.raw - square + 2.0 * cross
    ise = (N - 1) / N * double_sum + 1.0 / (np.sqrt(4.0 * np.pi) * N * h)
    np.testing.assert_allclose(ise + square - 2.0 * cross, ref["ise"], rtol=1e-9)
    np.testing.assert_allclose(res.details["params"], [m, s], rtol=1e-13)


def test_quadrature_families_agree_with_the_closed_form():
    # the families without a closed form smooth the density by quadrature;
    # sending the normal family down that path must reproduce its closed form
    from statspai.nonparametric import tests_density as td

    x, h = D["a"].to_numpy(), 0.4
    params = (float(x.mean()), float(x.std(ddof=1)))
    td._FAMILIES["_normal_by_quadrature"] = (stats.norm, None)
    try:
        closed = td._fan_statistic(x, "normal", params, h)
        quad = td._fan_statistic(x, "_normal_by_quadrature", params, h)
    finally:
        del td._FAMILIES["_normal_by_quadrature"]
    # raw is a difference of terms of order 0.3: quadrature error 1e-9
    np.testing.assert_allclose(quad[1], closed[1], rtol=0, atol=1e-8)
    np.testing.assert_allclose(quad[0], closed[0], rtol=0, atol=1e-5)


def test_fan_statistic_is_centred_under_the_null_at_every_sample_size():
    # known truth: under the null the statistic does not drift with n. With
    # estimated parameters its mean sits near -0.4 (measured over 200
    # samples: -0.37, -0.38, -0.34 at n = 100, 400, 1600). The statistic
    # before the fix, and GoFKernel::fan.test, fall like sqrt(n).
    rng = np.random.default_rng(20261220)
    means = {}
    for n, reps in ((100, 120), (800, 60)):
        t = [
            sp.npdens_test(rng.normal(size=n), n_boot=0).statistic for _ in range(reps)
        ]
        means[n] = float(np.mean(t))
        assert -0.8 < means[n] < 0.0
    assert abs(means[800] - means[100]) < 0.35
    drift = [g["mean"] for g in R["fan"]["gofkernel"]["null"]]
    # the reference as recorded: -2.1 at n = 100 and -3.9 at n = 400
    assert drift[0] < -1.5 and drift[1] < drift[0] - 1.0
