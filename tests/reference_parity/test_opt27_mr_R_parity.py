"""Options of the Mendelian-randomization estimators against R.

``_generate_opt27_mr.R`` ran mr.raps 0.4.3, GRAPPLE 0.2.2, the MR-BMA script
of its authors, MRPRESSO 1.0 and MRlap 0.0.3.3 at tuning constants, prior
standard deviations and p-value thresholds other than the defaults.
``mr_clust_R.json`` holds an mrclust run with a junk scale of the caller.

mr.raps and GRAPPLE stop their searches early; the script replaces the R
routines they call by the same ones at tight tolerances, so both sides are at
the solution of the same equations.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.mendelian.frontier import _mrlap
from statspai.mendelian.frontier.grapple import (
    _grapple_vcov,
    _loss_moments,
    _robust_rho,
)

FX = Path(__file__).parent / "_fixtures"


def _json(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


R = _json("opt27_mr_R.json")
D = pd.read_csv(FX / "mr_ldl.csv")
BX, BY, SX, SY = (D[c].to_numpy(dtype=float) for c in ("bx", "by", "bxse", "byse"))
ASSOC = pd.DataFrame(
    {
        "beta_x": BX,
        "se_x": SX,
        "beta_m": D["hdl"],
        "se_m": D["hdlse"],
        "beta_y": BY,
        "se_y": SY,
    }
)


@pytest.mark.parametrize("cell", sorted(R["raps"]))
def test_raps_tuning_constant(cell):
    ref = R["raps"][cell]
    r = sp.mr_raps(BX, BY, SX, SY, loss=ref["loss"], tuning_c=ref["k"], tol=1e-13)
    got = [r.estimate, r.se, r.tau2, r.tau2_se]
    want = [ref[k] for k in ("est", "se", "tau2", "tau2_se")]
    np.testing.assert_allclose(got, want, rtol=1e-8)


@pytest.mark.parametrize("cell", sorted(R["grapple"]))
def test_grapple_tuning_constant(cell):
    """GRAPPLE takes the variance of the biweight on a scale of maximum one
    and its slope on ``k**2 / 6``; its standard errors are reproduced with
    that mixture (docs/dev/cleanroom/grapple.md)."""
    ref = R["grapple"][cell]
    loss, k = ref["loss"], ref["k"]
    g = sp.grapple(BX, BY, SX, SY, loss=loss, k=k)
    got, want = [g.estimate, g.tau2], [ref["est"], ref["tau2"]]
    np.testing.assert_allclose(got, want, rtol=1e-8)
    se = [g.se, g.tau2_se]
    if loss == "tukey":
        rho = _robust_rho(loss, k)
        m, mix = _loss_moments(loss, rho, k), 6 / k**2
        V = _grapple_vcov(
            *(g.estimate, g.tau2, BX, BY, SX**2, SY**2, rho, m["score_sq"]),
            *(m["rho_var"] * mix**2, m["slope"], m["slope"]),
        )
        se = [np.sqrt(V[0, 0]), g.tau2_se * mix]
    np.testing.assert_allclose(se, [ref["se"], ref["tau2_se"]], rtol=1e-7)


def test_searches_end_at_the_same_point_from_any_start():
    """Stopping rules and starting values change the path, not the estimate."""
    a = sp.grapple(BX, BY, SX, SY)
    for kw in (
        dict(beta_init=0.5),
        dict(beta_init=5.0, tau2_init=0.05),
        dict(tol=1e-9),
        dict(max_iter=2000),
    ):
        b = sp.grapple(BX, BY, SX, SY, **kw)
        got = [b.estimate, b.tau2, b.se]
        np.testing.assert_allclose(got, [a.estimate, a.tau2, a.se], rtol=1e-7)
    a = sp.mr_raps(BX, BY, SX, SY, tol=1e-13, niter=200)
    b = sp.mr_raps(BX, BY, SX, SY)
    np.testing.assert_allclose([b.estimate, b.se], [a.estimate, a.se], rtol=1e-7)
    a = sp.mr_cml(BX, BY, SX, SY, n=100_000)
    b = sp.mr_cml(BX, BY, SX, SY, n=100_000, tol=1e-12, max_iter=100_000)
    assert a.K_selected == b.K_selected
    np.testing.assert_allclose([a.estimate, a.se], [b.estimate, b.se], rtol=1e-6)


BMA = pd.DataFrame(
    {"ldl": BX, "hdl": D["hdl"], "tg": D["tg"], "beta_y": BY, "se_y": SY}
)
THREE = ["ldl", "hdl", "tg"]


@pytest.mark.parametrize("cell", sorted(R["bma"]))
def test_bma_prior_standard_deviation(cell):
    ref = R["bma"][cell]
    r = sp.mr_bma(BMA, exposures=THREE, prior_inclusion=0.3, prior_sd=ref["sigma"])
    assert ref["tupel"] == ["1", "2", "3", "1,2", "1,3", "2,3", "1,2,3"]
    np.testing.assert_allclose(r.model_priors, ref["pp"], rtol=1e-11)
    np.testing.assert_allclose(r.marginal_inclusion, ref["pp_marginal"], rtol=1e-11)
    np.testing.assert_allclose(r.model_averaged_estimate, ref["bma"], rtol=1e-11)


def test_bma_bic_weights_refuse_a_prior_standard_deviation():
    """``method='bic'`` used to ignore it."""
    with pytest.raises(MethodIncompatibility, match="prior_sd"):
        sp.mr_bma(BMA, exposures=THREE, method="bic", prior_sd=2.0)


@pytest.mark.parametrize("size", [1, 2])
def test_bma_with_a_largest_model(size):
    """The posterior of the script's models of that size, rescaled to one."""
    ref = R["bma"]["sigma_0.1"]
    kw = dict(exposures=THREE, prior_inclusion=0.3, prior_sd=ref["sigma"])
    r = sp.mr_bma(BMA, max_model_size=size, **kw)
    sets = [t.split(",") for t in ref["tupel"]]
    pp = np.array([p for p, s in zip(ref["pp"], sets) if len(s) <= size])
    np.testing.assert_allclose(r.model_priors, pp / pp.sum(), rtol=1e-11)
    kept = [s for s in sets if len(s) <= size]
    inc = [sum(p for p, s in zip(pp, kept) if j in s) / pp.sum() for j in "123"]
    np.testing.assert_allclose(r.marginal_inclusion, inc, rtol=1e-11)


@pytest.mark.parametrize("cell", sorted(R["presso"]))
def test_presso_outlier_level(cell):
    """The second variant has a corrected p-value near 0.16: an outlier at
    the level 0.5, not at 0.01. The estimates given the set are not random."""
    ref = R["presso"][cell]
    s = pd.read_csv(FX / "opt27_mr_presso.csv")
    r = sp.mr_presso(
        s["bx"], s["by"], s["bxse"], s["byse"], n_boot=4000, sig_threshold=ref["level"]
    )
    assert list(r.outliers) == ref["outliers"]
    got = [r.raw_estimate, r.outlier_corrected_estimate]
    np.testing.assert_allclose(got, ref["est"], rtol=1e-12)
    got = [r.raw_se, r.outlier_corrected_se]
    np.testing.assert_allclose(got, ref["sd"], rtol=1e-12)


def test_presso_levels_select_different_sets():
    assert R["presso"]["level_0.01"]["outliers"] == [0]
    assert R["presso"]["level_0.5"]["outliers"] == [0, 1]


LAP = _json("mr_lap_R.json")["mrlap"]


def _lap(**kw):
    na, nb = float(LAP["n_exposure"]), float(LAP["n_outcome"])
    zx, zy = np.array(LAP["ivs"]["Z_exp"]), np.array(LAP["ivs"]["Z_out"])
    ld = LAP["LDSC"]
    return sp.mr_lap(
        *(zx / np.sqrt(na), zy / np.sqrt(nb)),
        *(np.full(zx.size, 1 / np.sqrt(na)), np.full(zx.size, 1 / np.sqrt(nb))),
        method="mrlap",
        n_exposure=na,
        n_outcome=nb,
        ldsc_intercept=ld["int_crosstrait"],
        ldsc_intercept_se=ld["int_crosstrait_se"],
        h2_exposure=ld["h2_exp"],
        h2_exposure_se=ld["h2_exp_se"],
        n_sim=100,
        **kw,
    )


@pytest.mark.parametrize("cell", sorted(R["lap"]))
def test_lap_selection_threshold(cell):
    """MRlap stops the search for the polygenicity short of the root (1e-5
    of its value). The correction is therefore compared at MRlap's own
    polygenicity, and ours is checked to be the root MRlap looks for."""
    ref, r = R["lap"][cell], _lap(threshold=R["lap"][cell]["threshold"])
    na, nb = float(LAP["n_exposure"]), float(LAP["n_outcome"])
    t = float(-stats.norm.ppf(ref["threshold"] / 2))
    lam = LAP["LDSC"]["int_crosstrait"] / np.sqrt(na * nb)
    given = _mrlap.corrected_effect(
        LAP["observed_effect"], lam, ref["pi_x"], ref["sigma2_x"], t, na
    )
    np.testing.assert_allclose(float(given), ref["alpha"], rtol=1e-12)
    own = _mrlap.corrected_effect(
        *(LAP["observed_effect"], lam, r.polygenicity),
        *(LAP["LDSC"]["h2_exp"] / (_mrlap.N_MARKERS_MRLAP * r.polygenicity), t, na),
    )
    np.testing.assert_allclose(r.estimate, float(own), rtol=1e-12)
    np.testing.assert_allclose(r.estimate, ref["alpha"], rtol=1e-4)


@pytest.mark.parametrize("markers", [500_000, _mrlap.N_MARKERS_MRLAP, 7_000_000])
def test_lap_number_of_markers(markers):
    """MRlap has 1,150,000 written in. For any number, the polygenicity must
    make the expected sum of squared effects of the selected markers equal to
    the observed one; the expectation is integrated here from the two normal
    distributions of the estimates."""
    r, na = _lap(n_markers=markers), float(LAP["n_exposure"])
    t = float(-stats.norm.ppf(5e-8 / 2))
    causal = LAP["LDSC"]["h2_exp"] / (markers * r.polygenicity) + 1 / na

    def selected(v):  # E[b^2; |b| > t / sqrt(n)], b ~ N(0, v)
        cut = t / np.sqrt(na * v)
        val, _ = integrate.quad(
            lambda z: 2 * v * z * z * stats.norm.pdf(z),
            *(cut, cut + 40),
            epsabs=0,
            epsrel=1e-12,
            limit=500,
        )
        return val

    pi = r.polygenicity
    expected = markers * (pi * selected(causal) + (1 - pi) * selected(1 / na))
    observed = np.sum(np.array(LAP["ivs"]["Z_exp"]) ** 2) / na
    np.testing.assert_allclose(expected, observed, rtol=1e-8)


@pytest.mark.parametrize(
    "option",
    [{"threshold": 1e-5}, {"n_markers": 500_000}, {"n_exposure": 5e4}, {"n_sim": 100}],
)
def test_lap_closed_form_refuses_the_inputs_of_mrlap(option):
    """The default method used to ignore them: the call returned the closed
    form, without overlap even the uncorrected estimate."""
    with pytest.raises(MethodIncompatibility, match="method='bdt2016'"):
        sp.mr_lap(BX, BY, SX, SY, **option)


def test_clust_junk_scale():
    """mrclust with ``junk_sd`` given, on ratios times 1e6 (it prints three
    decimals). Its BIC there exceeds the one of the ratios by
    ``2 n log(1e6)``. mrclust keeps the best of six starts; where that is a
    worse local maximum, ours has a lower BIC."""
    ref = _json("mr_clust_R.json")["fits"]["paper_eq8"]
    d = pd.read_csv(FX / "mr_clust_paper.csv")
    r = sp.mr_clust(
        *(d["bx"], d["by"], d["bxse"], d["byse"]),
        junk_sd=ref["junk_sd"],
        K_range=(1, 8),
        n_starts=40,
        tol=1e-12,
    )
    bic = np.array(ref["bic"]).reshape(-1, 6).min(axis=1)
    bic = bic - 2 * len(d) * np.log(ref["scale"])
    ours = np.array([r.bic[k] for k in range(1, 9)])
    gap = ours - bic[:8]
    assert np.all(gap < 1e-7) and np.sum(np.abs(gap) < 1e-7) >= 3, gap


def test_clust_without_the_null_cluster():
    """mrclust always has the null component. Data without null variants:
    the fit without it has the likelihood of the fit with it, whose null
    weight is zero, and one parameter less."""
    rng = np.random.default_rng(5)
    bx, s = rng.uniform(0.1, 0.3, 60), np.full(60, 0.004)
    by = bx * np.repeat([1.5, -1.5], 30) + rng.normal(0, 0.004, 60)
    a = sp.mr_clust(bx, by, s, s, K_range=(3, 3), tol=1e-13, junk_sd=50.0)
    b = sp.mr_clust(
        bx, by, s, s, K_range=(2, 2), include_null=False, junk_sd=50.0, tol=1e-13
    )
    col, pick = "estimate", "component"
    ea, eb = a.cluster_estimates, b.cluster_estimates
    assert "null" not in set(eb[pick])
    np.testing.assert_allclose(
        np.sort(eb.loc[eb[pick] == "substantive", col]),
        np.sort(ea.loc[ea[pick] == "substantive", col]),
        rtol=1e-9,
    )
    np.testing.assert_allclose(b.bic[2] + np.log(60), a.bic[3], rtol=1e-9)


@pytest.mark.parametrize(
    "words, name",
    [
        (("mediation", "mr_mediation", "two_step"), "mr_mediation"),
        (("bma", "mr_bma", "bayesian_model_averaging"), "mr_bma"),
        (("mvmr", "multivariable", "mr_multivariable"), "mr_multivariable"),
    ],
)
def test_words_of_mr_run_the_function(words, name):
    kw = {} if name == "mr_mediation" else {"exposures": ["beta_x", "beta_m"]}
    direct = vars(getattr(sp, name)(ASSOC, **kw))
    for word in words:
        got = vars(sp.mr(word, snp_associations=ASSOC, **kw))
        assert set(got) == set(direct)
        for key, value in direct.items():
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(got[key], value)
            elif isinstance(value, pd.Series):
                pd.testing.assert_series_equal(got[key], value)
            else:
                np.testing.assert_equal(got[key], value)


@pytest.mark.parametrize(
    "roles",
    [
        ("y", "x", "m"),
        ("q", "y", "x"),
        ("m", "y", "x"),
        ("m", "x", "y"),
        ("x", "y", "m"),
    ],
)
def test_mediation_columns_may_carry_the_default_names_of_other_roles(roles):
    """An outcome column called ``beta_m`` used to stop with a shape error."""
    plain = sp.mr_mediation(ASSOC)
    names, kw = {}, {}
    for old, new, role in zip("xmy", roles, ("exposure", "mediator", "outcome")):
        names.update({f"beta_{old}": f"beta_{new}", f"se_{old}": f"se_{new}"})
        kw.update({f"beta_{role}": f"beta_{new}", f"se_{role}": f"se_{new}"})
    r = sp.mr_mediation(ASSOC.rename(columns=names), **kw)
    for key in ("total_effect", "direct_effect", "direct_effect_se"):
        assert getattr(r, key) == getattr(plain, key)
