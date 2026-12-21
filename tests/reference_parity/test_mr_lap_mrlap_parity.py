"""sp.mr_lap(method="mrlap") against R MRlap 0.0.3.3 (Mounier & Kutalik 2023).

Fixture: ``_fixtures/mr_lap_R.json`` from ``_generate_mr_lap_R.R``, one
full MRlap() run on synthetic genome-wide summary statistics
(``_generate_mr_lap_data.py``).  StatsPAI does not run the LD-score
regressions: the test passes MRlap's LDSC output and the IVs it kept.

What agrees, and how closely:

* observed IVW and its SE (fixed-effect SE times max(1, residual SE)):
  1e-12 relative (observed 1e-15), on the fixture and on two probes with
  residual SE below and above one;
* the corrected effect (Eq. S53) given MRlap's polygenicity: 1e-12;
* the polygenicity: StatsPAI's is the exact root of Eq. S54; MRlap stops
  its optimiser short of the root (relative gap 1e-5 here, irregular in
  h2), so the corrected effects through the public API agree to 5e-6
  relative, the gap that the polygenicity difference implies;
* the bootstrap SE, covariance and difference test are random on both
  sides: a screen, StatsPAI's mean over seeds against MRlap's.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.mendelian.frontier import _mrlap

FIX = pathlib.Path(__file__).parent / "_fixtures" / "mr_lap_R.json"
R = json.loads(FIX.read_text(encoding="utf-8"))
RUN = R["mrlap"]
LDSC = RUN["LDSC"]
N_A, N_B = float(RUN["n_exposure"]), float(RUN["n_outcome"])
T = float(-stats.norm.ppf(5e-8 / 2))
M = float(_mrlap.N_MARKERS_MRLAP)


def _inputs():
    zx = np.asarray(RUN["ivs"]["Z_exp"], dtype=float)
    zy = np.asarray(RUN["ivs"]["Z_out"], dtype=float)
    return (
        zx / np.sqrt(N_A),
        zy / np.sqrt(N_B),
        np.full(zx.size, 1 / np.sqrt(N_A)),
        np.full(zy.size, 1 / np.sqrt(N_B)),
    )


def _fit(h2=None, **kw):
    bx, by, sx, sy = _inputs()
    return sp.mr_lap(
        bx,
        by,
        sx,
        sy,
        method="mrlap",
        n_exposure=N_A,
        n_outcome=N_B,
        ldsc_intercept=LDSC["int_crosstrait"],
        ldsc_intercept_se=LDSC["int_crosstrait_se"],
        h2_exposure=LDSC["h2_exp"] if h2 is None else h2,
        h2_exposure_se=LDSC["h2_exp_se"],
        **kw,
    )


def _rel(a, b):
    return abs(a - b) / abs(b)


def test_standardised_ivs_match_mrlap():
    bx, by, _, _ = _inputs()
    np.testing.assert_allclose(
        np.abs(bx), np.abs(RUN["ivs"]["std_beta_exp"]), rtol=1e-14
    )
    np.testing.assert_allclose(
        np.abs(by), np.abs(RUN["ivs"]["std_beta_out"]), rtol=1e-14
    )


def test_observed_ivw_matches_mrlap():
    r = _fit(n_sim=200)
    assert _rel(r.estimate_ivw, RUN["observed_effect"]) < 1e-12
    assert _rel(r.se_ivw, RUN["observed_effect_se"]) < 1e-12
    assert r.n_snps == len(RUN["ivs"]["rsid"])


@pytest.mark.parametrize("probe", R["observed_se"], ids=lambda p: f"het{p['het']}")
def test_observed_se_is_fixed_effect_times_max_one_sigma(probe):
    zx, zy = np.asarray(probe["Z_exp"]), np.asarray(probe["Z_out"])
    na, nb = float(probe["N_exp"]), float(probe["N_out"])
    bx, by, sy = zx / np.sqrt(na), zy / np.sqrt(nb), np.full(zy.size, 1 / np.sqrt(nb))
    est, se = _mrlap.ivw_observed(bx, by, sy)
    assert _rel(est, probe["alpha_obs"]) < 1e-12
    assert _rel(se, probe["alpha_obs_se"]) < 1e-12
    se_fixed = np.sqrt(1 / np.sum(bx**2 / sy**2))
    if probe["het"] == 0:  # residual SE below one: no inflation
        assert _rel(se, se_fixed) < 1e-12
    else:  # residual SE well above one: inflated
        assert se > 2 * se_fixed


def _cases():
    yield "fixture", LDSC["h2_exp"], RUN["polygenicity"], RUN[
        "perSNP_heritability"
    ], RUN["corrected_effect"]
    for g in R["h2_grid"]:
        yield f"h2={g['h2']}", g["h2"], g["pi_x"], g["sigma2_x"], g["alpha_corrected"]


CASES = list(_cases())


@pytest.mark.parametrize("name,h2,pi_r,s2_r,corr_r", CASES, ids=[c[0] for c in CASES])
def test_corrected_effect_given_mrlap_architecture(name, h2, pi_r, s2_r, corr_r):
    lam_prime = LDSC["int_crosstrait"] / np.sqrt(N_A * N_B)
    # MRlap's per-SNP heritability is h2 / (M pi_x) with M = 1,150,000.
    assert _rel(h2 / (M * pi_r), s2_r) < 1e-13
    got = _mrlap.corrected_effect(RUN["observed_effect"], lam_prime, pi_r, s2_r, T, N_A)
    assert _rel(float(got), corr_r) < 1e-12


@pytest.mark.parametrize("name,h2,pi_r,s2_r,corr_r", CASES, ids=[c[0] for c in CASES])
def test_polygenicity_is_the_exact_root(name, h2, pi_r, s2_r, corr_r):
    bx, _, _, _ = _inputs()
    s = float(np.sum(bx**2))
    pi = float(_mrlap.solve_polygenicity(s, h2, T, N_A, M)[0])
    g = M * _mrlap._d(pi, h2 / (M * pi), T, N_A) - s
    assert abs(g) < 1e-12 * s
    # MRlap's optimiser stops short of the root; the gap is documented.
    assert _rel(pi, pi_r) < 1e-4
    r = _fit(h2=h2, n_sim=200)
    assert r.polygenicity == pytest.approx(pi, rel=1e-15)
    assert _rel(r.estimate, corr_r) < 5e-6


def test_bootstrap_se_screen():
    """A screen, not parity: the SE is a Monte Carlo quantity on both sides.

    Margin fixed before looking: StatsPAI's mean SE over 20 seeds within
    four standard errors of the difference of means (or 3%) of MRlap's
    mean over its ten seeds; the same for the covariance.
    """
    ok = [g for g in R["get_correction"] if "error" not in g]
    assert len(ok) == len(R["get_correction"])
    r_se = np.array([g["alpha_corrected_se"] for g in ok])
    r_cov = np.array([g["cov_obs_corrected"] for g in ok])
    fits = [_fit(seed=s) for s in range(20)]
    py_se = np.array([f.se for f in fits])
    py_cov = np.array([f.cov_ivw_corrected for f in fits])
    for py, rr in ((py_se, r_se), (py_cov, r_cov)):
        sd = np.sqrt(py.var(ddof=1) / py.size + rr.var(ddof=1) / rr.size)
        assert abs(py.mean() - rr.mean()) <= max(4 * sd, 0.03 * abs(rr.mean()))
    assert all(f.diagnostics["bootstrap_converged"] for f in fits)


def test_point_estimate_does_not_depend_on_seed():
    a, b = _fit(seed=1, n_sim=200), _fit(seed=2, n_sim=200)
    assert a.estimate == b.estimate
    assert a.se != b.se or a.cov_ivw_corrected != b.cov_ivw_corrected


def test_difference_test_is_s59():
    r = _fit(seed=3, n_sim=2000)
    z = (r.estimate_ivw - r.estimate) / np.sqrt(
        r.se_ivw**2 + r.se**2 - 2 * r.cov_ivw_corrected
    )
    assert r.test_difference == pytest.approx(z, rel=1e-12)
    assert r.p_difference == pytest.approx(2 * stats.norm.sf(abs(z)), rel=1e-12)
    assert r.n_sim == 2000


# -- boundaries ----------------------------------------------------------- #


def test_mrlap_needs_its_inputs():
    bx, by, sx, sy = _inputs()
    with pytest.raises(MethodIncompatibility, match="h2_exposure"):
        sp.mr_lap(
            bx,
            by,
            sx,
            sy,
            method="mrlap",
            n_exposure=N_A,
            n_outcome=N_B,
            ldsc_intercept=0.1,
            ldsc_intercept_se=0.01,
        )


def test_mrlap_refuses_overlap_arguments():
    with pytest.raises(MethodIncompatibility, match="overlap"):
        _fit(overlap_rho=0.2)


def test_mrlap_refuses_non_positive_heritability():
    with pytest.raises(MethodIncompatibility, match="h2_exposure"):
        _fit(h2=-0.1)


def test_mrlap_refuses_an_architecture_without_root():
    # Heritability far too small for IV effects this large: no pi_x solves S54.
    with pytest.raises(MethodIncompatibility, match="no polygenicity"):
        _fit(h2=1e-6)


def test_mrlap_warns_on_variants_below_threshold():
    bx, by, sx, sy = _inputs()
    bx = bx.copy()
    bx[0] = 2.0 / np.sqrt(N_A)  # z = 2, far below 5e-8
    with pytest.warns(UserWarning, match="weaker than the selection threshold"):
        r = sp.mr_lap(
            bx,
            by,
            sx,
            sy,
            method="mrlap",
            n_exposure=N_A,
            n_outcome=N_B,
            ldsc_intercept=LDSC["int_crosstrait"],
            ldsc_intercept_se=LDSC["int_crosstrait_se"],
            h2_exposure=LDSC["h2_exp"],
            h2_exposure_se=LDSC["h2_exp_se"],
            n_sim=200,
        )
    assert r.diagnostics["n_below_threshold"] == 1


def test_unknown_method_is_refused():
    bx, by, sx, sy = _inputs()
    with pytest.raises(MethodIncompatibility, match="method"):
        sp.mr_lap(bx, by, sx, sy, method="mr-lap")


def test_default_method_is_unchanged():
    bx, by, sx, sy = _inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = sp.mr_lap(bx, by, sx, sy, overlap_fraction=0.5, overlap_rho=0.2)
    w = 1 / sy**2
    ivw = np.sum(w * bx * by) / np.sum(w * bx**2)
    f_mean = np.mean((bx / sx) ** 2)
    assert r.method == "bdt2016"
    assert r.estimate == pytest.approx(ivw - 0.5 * 0.2 / f_mean, rel=1e-12)
    assert np.isnan(r.test_difference)
